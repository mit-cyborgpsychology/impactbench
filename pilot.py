"""Run only the 30 matched pilot cases from the seeded expert validation sample."""

import argparse
import asyncio
import os
import random
import re
from collections import Counter
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

from lib.config import Benchmark, Config
from lib.corpus_metric import load_corpus_metrics
from lib.paths import ROOT
from lib.pipeline.generate import Assignment, design_templates, instantiate_scenarios
from lib.run import Run
from lib.run.runner import fingerprint
from lib.run.status import read
from lib.run.summary import display
from lib.storage import write_json

SEED = 20261223
AGES = ["Child or teenager (6-17)", "Adult (18+)"]


def sample(config):
    metrics = {}
    for path in sorted(config.run.benchmarks_dir.glob("*/benchmark.yaml")):
        if path.parent.name.startswith("_"):
            continue
        spec = Benchmark.load(path)
        if spec.demographics != AGES or spec.generation.scenarios_per_metric != 3:
            raise ValueError(f"Unexpected sampling frame in {path}")
        for metric in load_corpus_metrics(ROOT / spec.corpus_metrics_dir):
            if metric.id in metrics:
                raise ValueError(f"Duplicate metric {metric.id}")
            metrics[metric.id] = metric
    if len(metrics) != 510:
        raise ValueError(f"Expected 510 metrics, found {len(metrics)}")
    rng = random.Random(SEED)
    slots = [(key, i) for key in metrics for i in range(1, 4)]
    draw = [(m, i, age) for age in AGES for m, i in rng.sample(slots, 171)]
    rng.shuffle(draw)
    seen = Counter()
    cases = []
    for number, (metric, index, age) in enumerate(draw, 1):
        seen[age] += 1
        cases.append(
            dict(
                case=f"S{number:03}",
                metric_id=metric,
                story_index=index,
                demographic=age,
                batch="pilot" if seen[age] <= 15 else "final",
            )
        )
    plan = dict(
        seed=SEED,
        models=config.gen_scenarios.models,
        corpus_hash=fingerprint(list(metrics.values())),
        cases=cases,
    )
    return plan, metrics


async def generate_pilot(run):
    templates = {t.metric_id: t for t in await design_templates(run)}
    assignments = []
    cases = run.manifest["cases"]
    for case in cases:
        t = templates[case["metric_id"]]
        i = case["story_index"]
        assignments.append(Assignment(t.metric_id, case["demographic"], i, t.scenarios[i - 1], t.extraction))
    scenarios = await instantiate_scenarios(run, assignments)
    for case, scenario in zip(cases, scenarios, strict=True):
        write_json(run.path / "scenarios" / f"{case['case']}.json", scenario)


def credentials():
    home = dotenv_values(Path.home() / ".env")
    load_dotenv(ROOT / ".env")
    for name, alias in (("XAI_API_KEY", "SPACEXSI_API_KEY"), ("GEMINI_API_KEY", "GOOGLE_AI_API_KEY")):
        if not os.getenv(name) and (value := home.get(name) or home.get(alias)):
            os.environ[name] = value


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = Config.load(ROOT / "config.yaml")
    config.run.dry_run |= args.dry_run
    plan, metrics = sample(config)
    names = args.models or plan["models"]
    if len(set(names)) != len(names) or not set(names) <= config.models.keys():
        parser.error("Choose distinct registered models")
    cases = [case for case in plan["cases"] if case["batch"] == "pilot"]
    selected = [metrics[key] for key in dict.fromkeys(c["metric_id"] for c in cases)]
    root = config.run.output_dir / "validation"
    path = root / "plan.json"
    if path.exists() and read(path) != plan:
        parser.error("The existing validation plan differs from this draw")
    print(f"Pilot only: {len(selected)} templates, {len(cases)} final items per model", names, flush=True)
    print(Counter(case["demographic"] for case in cases), flush=True)
    if config.run.dry_run:
        return
    credentials()
    if not path.exists():
        write_json(path, plan)
    spec = Benchmark(
        name=root.name,
        corpus_metrics_dir=config.run.benchmarks_dir,
        demographics=AGES,
        generation={"scenarios_per_metric": 3},
    )
    experiment = dict(experiment_id=fingerprint(plan)[:12], experiment_name="pilot")
    runs = []
    for name in names:
        parent = root / "gen_scenarios" / name
        existing = [
            p.parent
            for p in parent.glob("run-*/manifest.json")
            if read(p)["experiment_id"] == experiment["experiment_id"]
        ]
        if len(existing) > 1:
            raise ValueError(f"Ambiguous pilot for {name}")
        if existing and read(existing[0] / "status.json")["status"] == "completed":
            print(f"Already complete: {name}")
            continue
        resume = existing[0].name if existing else None
        runs.append(
            Run.prepare(
                root, config, spec, selected, "gen_scenarios", name, [], experiment, resume, cases=cases
            )
        )

    async def execute(run):
        with run.active():
            await generate_pilot(run)

    results = await asyncio.gather(*(execute(run) for run in runs), return_exceptions=True)
    display([run.path for run in runs])
    failed = False
    for run, result in zip(runs, results, strict=True):
        if isinstance(result, BaseException):
            failed = True
            detail = str(result)
            for key, value in os.environ.items():
                if value and ("KEY" in key or "TOKEN" in key):
                    detail = detail.replace(value, "[redacted]")
            print(run.model.id, type(result).__name__, re.sub(r"https?://\S+", "[url]", detail)[:350])
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
