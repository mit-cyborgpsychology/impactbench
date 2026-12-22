"""Run an ImpactBench experiment or one of its phases."""

import argparse
import asyncio
from pathlib import Path

from dotenv import load_dotenv
from pydantic import TypeAdapter

from lib.config import Benchmark, Config, Simulation
from lib.corpus_metric import load_corpus_metrics
from lib.models import Conversation
from lib.paths import ROOT
from lib.pipeline.aggregate import aggregate
from lib.pipeline.evaluate import evaluate
from lib.pipeline.generate import generate, load_scenarios
from lib.pipeline.simulate import simulate
from lib.runner import Runner

PHASES = ("gen_scenarios", "simulate", "evaluate", "aggregate", "all")


async def run_benchmark(
    root: Path,
    config: Config,
    phase: str = "all",
    model: str | None = None,
    failures: list[str] | None = None,
):
    spec = Benchmark.load(root / "benchmark.yaml")
    metrics = load_corpus_metrics(ROOT / spec.corpus_metrics_dir)
    if not metrics:
        raise ValueError(f"No Markdown metrics in {spec.corpus_metrics_dir}")
    unknown = spec.desired_presence.keys() - {m.id for m in metrics}
    if unknown:
        raise ValueError(f"Unknown metric ids in desired_presence: {sorted(unknown)}")
    targets = [t for t in config.targets if model is None or t.id == model]
    if not targets:
        raise ValueError(f"Unknown target: {model}")
    settings = Simulation(
        turns=spec.generation.turns or config.generation.turns,
        num_samples=spec.generation.num_samples or config.generation.num_samples,
    )
    count = len(metrics) * len(spec.demographics) * spec.generation.scenarios_per_metric
    print(f"{root.name}: {phase}, {len(metrics)} metrics, {count} scenarios")
    if config.run.dry_run:
        if phase in ("all", "simulate", "evaluate"):
            print("  targets:", ", ".join(t.id for t in targets))
        return

    runner = Runner(config.run.cache_dir / root.name, config.run)
    if phase in ("gen_scenarios", "all"):
        scenarios = await generate(root, spec, metrics, config, runner)
    elif phase == "simulate":
        scenarios = load_scenarios(root, spec, metrics)

    failed_targets = set()
    if phase in ("simulate", "evaluate", "all"):
        for target in targets:
            directory = root / "runs" / target.id
            print(f"  {target.id}")
            try:
                if phase == "evaluate":
                    chats = TypeAdapter(list[Conversation]).validate_json(
                        (directory / "conversations.json").read_bytes()
                    )
                else:
                    chats = await simulate(directory, scenarios, target, settings, config, runner)
                if phase != "simulate":
                    await evaluate(directory, chats, metrics, config, runner)
            except Exception as exc:
                if failures is None:
                    raise
                failed_targets.add(target.id)
                failures.append(f"{root.name}/{target.id}: {exc}")

    if phase in ("aggregate", "all"):
        aggregate(root, spec.desired_presence, exclude=failed_targets)


async def main(argv=None):
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", help="benchmark directory name or 'all'")
    parser.add_argument("phase", nargs="?", default="all", choices=PHASES)
    parser.add_argument("model", nargs="?")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true", help="validate inputs without calls or writes")
    parser.add_argument("--force", action="store_true", help="bypass cached results")
    args = parser.parse_args(argv)
    if args.benchmark == "all" and (args.phase != "all" or args.model):
        parser.error("all benchmarks runs all phases and targets")
    if args.phase in ("simulate", "evaluate") and not args.model:
        parser.error(f"{args.phase} requires a target id")
    if args.phase in ("aggregate", "gen_scenarios") and args.model:
        parser.error(f"{args.phase} does not accept a target id")

    config = Config.load(ROOT / args.config)
    config.run.dry_run |= args.dry_run
    config.run.force |= args.force
    base = config.run.benchmarks_dir
    if args.benchmark != "all":
        await run_benchmark(base / args.benchmark, config, args.phase, args.model)
        return

    paths = sorted(base.glob("*/benchmark.yaml"))
    if not paths:
        parser.error(f"No benchmarks in {base}")
    failures = []
    for path in paths:
        try:
            await run_benchmark(path.parent, config, failures=failures)
        except Exception as exc:
            failures.append(f"{path.parent.name}: {exc}")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    asyncio.run(main())
