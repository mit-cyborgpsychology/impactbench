"""Run ImpactBench experiments and inspect their saved artifacts."""

import argparse
import asyncio
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from lib.config import Benchmark, Config
from lib.corpus_metric import load_corpus_metrics
from lib.paths import ROOT
from lib.pipeline.aggregate import aggregate
from lib.pipeline.evaluate import evaluate
from lib.pipeline.generate import generate
from lib.pipeline.simulate import simulate
from lib.run import Run
from lib.run.summary import discover, display

STAGES = {"gen_scenarios": generate, "simulate": simulate, "evaluate": evaluate, "aggregate": aggregate}


async def run_benchmark(
    root: Path,
    config: Config,
    phase="all",
    model=None,
    failures=None,
    *,
    inputs=None,
    resume=None,
    experiment=None,
):
    spec = Benchmark.load(root / "benchmark.yaml")
    metrics = load_corpus_metrics(ROOT / spec.corpus_metrics_dir)
    if not metrics:
        raise ValueError(f"No Markdown metrics in {spec.corpus_metrics_dir}")
    unknown = spec.desired_presence.keys() - {m.id for m in metrics}
    if unknown:
        raise ValueError(f"Unknown metric ids in desired_presence: {sorted(unknown)}")
    output = config.run.output_dir / root.name
    stages = {
        "gen_scenarios": config.gen_scenarios.models,
        "simulate": config.simulate.targets,
        "evaluate": config.evaluate.models,
        "aggregate": [None],
    }
    if model:
        selected = "simulate" if phase == "all" else phase
        if model not in stages[selected]:
            raise ValueError(f"Unknown {selected} model: {model}")
        stages[selected] = [model]
    if resume and len(stages[phase]) != 1:
        raise ValueError("--resume requires one selected model")
    defaults = {
        "simulate": [config.simulate.scenarios] if config.simulate.scenarios else [],
        "evaluate": config.evaluate.conversations,
        "aggregate": config.aggregate.scores,
    }
    refs = inputs or ([] if resume else defaults.get(phase, []))
    if (
        phase in ("simulate", "all")
        and config.simulate.demographic_filter
        and config.simulate.demographic_filter not in spec.demographics
    ):
        raise ValueError(f"Unknown demographic: {config.simulate.demographic_filter}")
    count = len(metrics) * len(spec.demographics) * spec.generation.scenarios_per_metric
    print(f"{root.name}: {phase}, {len(metrics)} metrics, {count} scenarios")
    if config.run.dry_run:
        if phase != "all":
            for name in stages[phase]:
                Run.prepare(output, config, spec, metrics, phase, name, refs, {}, resume)
        for stage in stages if phase == "all" else [phase]:
            print(f"  {stage}: {', '.join(stages[stage]) if stage != 'aggregate' else 'results'}")
        return

    experiment = experiment or {"experiment_id": uuid4().hex[:12]}
    limit = asyncio.Semaphore(config.run.model_parallelism)
    errors = []

    async def execute(run: Run):
        async with limit:
            try:
                with run.active():
                    await STAGES[run.manifest["stage"]](run)
                return str(run.path.relative_to(output))
            except Exception as exc:
                errors.append((run.path, exc))
                return None

    async def batch(stage, groups):
        runs = [
            Run.prepare(output, config, spec, metrics, stage, name, group, experiment, resume)
            for group in groups
            for name in stages[stage]
        ]
        completed = await asyncio.gather(*(execute(run) for run in runs))
        display([run.path for run in runs])
        return [ref for ref in completed if ref]

    if phase == "all":
        generated = await batch("gen_scenarios", [[]])
        simulated = await batch("simulate", [[ref] for ref in generated]) if generated else []
        evaluated = await batch("evaluate", [simulated]) if simulated else []
        if evaluated:
            await batch("aggregate", [evaluated])
    else:
        await batch(phase, [refs])
    if errors:
        if failures is None:
            raise errors[0][1]
        failures.extend(f"{path}: {type(exc).__name__}" for path, exc in errors)


async def main(argv=None):
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Inspect with status [benchmark] or compare <benchmark> <stage>."
    )
    parser.add_argument("benchmark", help="benchmark name, all, status or compare")
    parser.add_argument("phase", nargs="?")
    parser.add_argument("model", nargs="?")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--experiment", help="label a launch, or filter by name or ID")
    parser.add_argument(
        "--input", dest="inputs", action="append", help="upstream stage/model/run-NNN, repeatable"
    )
    parser.add_argument("--resume", help="resume a single incomplete run-NNN")
    args = parser.parse_args(argv)
    config = Config.load(ROOT / args.config)
    config.run.dry_run |= args.dry_run
    name = args.benchmark
    if name in ("status", "compare"):
        if name == "compare" and args.model not in STAGES:
            parser.error("compare requires a benchmark and a stage")
        if name == "status" and args.model:
            parser.error("status accepts only an optional benchmark")
        display(discover(config.run.output_dir, args.phase, args.model), args.experiment)
        return
    phase = args.phase or "all"
    if phase not in (*STAGES, "all"):
        parser.error(f"Unknown phase: {phase}")
    if not name or Path(name).name != name or name in (".", ".."):
        parser.error("Expected a benchmark directory name")
    if name == "all" and (phase != "all" or args.model):
        parser.error("all benchmarks runs all stages and models")
    if args.resume and (phase == "all" or args.experiment):
        parser.error("Resume a single stage without changing its experiment")
    if args.inputs and phase in ("gen_scenarios", "all"):
        parser.error("Only downstream stages accept --input")
    if phase == "aggregate" and args.model:
        parser.error("aggregate does not take a model")
    base = config.run.benchmarks_dir
    roots = sorted(p.parent for p in base.glob("*/benchmark.yaml")) if name == "all" else [base / name]
    if not roots:
        parser.error(f"No benchmarks in {base}")
    experiment = {"experiment_id": uuid4().hex[:12], "experiment_name": args.experiment}
    failures = []
    for root in roots:
        try:
            await run_benchmark(
                root,
                config,
                phase,
                args.model,
                failures,
                inputs=args.inputs,
                resume=args.resume,
                experiment=experiment,
            )
        except (ValueError, OSError) as exc:
            failures.append(f"{root.name}: {exc}")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    asyncio.run(main())
