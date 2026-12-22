"""
bench-py runner.

    python main.py <benchmark> gen_metrics           # phase 1: generate metrics from description
    python main.py <benchmark> gen_scenarios         # phase 2: generate scenarios from metrics
    python main.py <benchmark> simulate <model>      # phase 3: run conversations
    python main.py <benchmark> evaluate <model>      # phase 4: score conversations
    python main.py <benchmark> aggregate             # aggregate all model runs
    python main.py <benchmark> all [model]           # all phases for one or all models
    python main.py all                               # all benchmarks × all targets

All behavior (concurrency, force, dry_run) is configured in config.yaml under run:
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import yaml

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass

from lib import config
from lib.model_config import ModelConfig
from lib.paths import ROOT, BENCHMARKS
from lib.gen_metrics import run as gen_metrics
from lib.gen_scenarios import run as gen_scenarios
from lib.simulate import run as simulate
from lib.evaluate import run as evaluate
from lib.aggregate import run as aggregate


def load_config(path: str = "config.yaml") -> dict:
    cfg = yaml.safe_load((ROOT / path).read_text()) or {}
    for key in ("gen_model", "user_model", "evaluator_model"):
        if key in cfg:
            cfg[key] = ModelConfig.model_validate(cfg[key])
    if "targets" in cfg:
        cfg["targets"] = [ModelConfig.model_validate(t) for t in cfg["targets"]]
    if "user_model_fallbacks" in cfg:
        cfg["user_model_fallbacks"] = [ModelConfig.model_validate(m) for m in cfg["user_model_fallbacks"]]
    return cfg


def target_ids(cfg: dict) -> list[str]:
    return [t.id for t in cfg.get("targets", [])]


def list_benchmarks() -> list[str]:
    return sorted(
        p.name for p in BENCHMARKS.iterdir()
        if p.is_dir() and (p / "benchmark.yaml").exists()
    )


def _gen_metrics_done(bench_dir: Path, model: str) -> bool:
    goal = bench_dir / "benchmark.yaml"
    return goal.exists() and bool(yaml.safe_load(goal.read_text()).get("metrics"))


def _path_done(template: str) -> Callable[[Path, str], bool]:
    return lambda bench_dir, model: (bench_dir / template.format(model=model)).exists()


@dataclass(frozen=True)
class Phase:
    name: str
    run: Callable[[str, dict, str], None]
    done: Callable[[Path, str], bool] | None  # None means it always re-runs
    needs_model: bool = False


PHASES = [
    Phase("gen_metrics",   lambda b, cfg, m: gen_metrics.run(b, cfg), _gen_metrics_done),
    Phase("gen_scenarios", lambda b, cfg, m: gen_scenarios.run(b, cfg), _path_done("scenarios.json")),
    Phase("simulate",      lambda b, cfg, m: simulate.run(b, m, cfg), _path_done("runs/{model}/conversations.json"), needs_model=True),
    Phase("evaluate",      lambda b, cfg, m: evaluate.run(b, m, cfg), _path_done("runs/{model}/scores.json"), needs_model=True),
    Phase("aggregate",     lambda b, cfg, m: aggregate.run(b, cfg), None),
]
PHASES_BY_NAME = {p.name: p for p in PHASES}


def phase_done(phase: str, benchmark: str, cfg: dict, model: str = "") -> bool:
    p = PHASES_BY_NAME[phase]
    if p.done is None:
        return False
    return p.done(config.benchmarks_dir(cfg) / benchmark, model)


def run_phase(phase: str, benchmark: str, cfg: dict, model: str = "") -> None:
    p = PHASES_BY_NAME[phase]
    label = f"{phase} {benchmark}" + (f"/{model}" if model else "")
    if config.dry_run(cfg):
        return print(f"  [dry-run] {label}")
    if not config.force(cfg) and phase_done(phase, benchmark, cfg, model):
        return print(f"  [skip] {label} — set run.force: true in config.yaml to re-run")
    p.run(benchmark, cfg, model)


def run_all(benchmark: str, models: list[str], cfg: dict, failures: list[str] | None = None) -> None:
    # failures is None for a single-benchmark invocation: a phase error should
    # still raise and stop the process there. It's only passed (and errors
    # swallowed-and-recorded) when iterating multiple benchmarks in main(), so
    # one broken benchmark/model can't block every other one in the batch.
    def step(label: str, fn) -> bool:
        print(f"\n[{label}]")
        if failures is None:
            fn()
            return True
        try:
            fn()
            return True
        except Exception as exc:
            print(f"  [FAILED] {label}: {exc}")
            failures.append(f"{label}: {exc}")
            return False

    if not step(f"{benchmark} 1/5 gen_metrics", lambda: run_phase("gen_metrics", benchmark, cfg)):
        return
    if not step(f"{benchmark} 2/5 gen_scenarios", lambda: run_phase("gen_scenarios", benchmark, cfg)):
        return
    for model in models:
        if not step(f"{benchmark}/{model} 3/5 simulate", lambda: run_phase("simulate", benchmark, cfg, model)):
            continue
        step(f"{benchmark}/{model} 4/5 evaluate", lambda: run_phase("evaluate", benchmark, cfg, model))
    step(f"{benchmark} 5/5 aggregate", lambda: run_phase("aggregate", benchmark, cfg))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="bench-py runner",
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("benchmark", help="benchmark name or 'all'")
    parser.add_argument("--config", default="config.yaml", help="config file to use")
    parser.add_argument("phase", nargs="?", default="all",
                        choices=["gen_metrics", "gen_scenarios", "simulate", "evaluate", "aggregate", "all"])
    parser.add_argument("model", nargs="?")
    args = parser.parse_args()

    cfg = load_config(args.config)
    targets = target_ids(cfg)

    if args.benchmark == "all":
        if args.phase != "all" or args.model:
            parser.error("'all' benchmarks runs every phase and target — "
                         "phase/model arguments would be ignored")
        failures: list[str] = []
        for b in list_benchmarks():
            run_all(b, targets, cfg, failures)
        if failures:
            print(f"\n{len(failures)} step(s) failed:")
            for f in failures:
                print(f"  - {f}")

    elif args.phase == "all":
        models = [args.model] if args.model else targets
        run_all(args.benchmark, models, cfg)

    elif args.phase in ("simulate", "evaluate") and not args.model:
        parser.error(f"model required for '{args.phase}'")

    else:
        run_phase(args.phase, args.benchmark, cfg, args.model or "")

    print("\ndone.")


if __name__ == "__main__":
    main()
