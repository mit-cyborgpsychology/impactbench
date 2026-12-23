"""Generate the held-out expert validation panels, reusing verified pilot templates."""

import argparse
import asyncio
import os
import random
import re
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256

from lib.config import Benchmark, Config
from lib.llm import _resolve_env
from lib.models import Scenario, Template
from lib.paths import PROMPTS, ROOT
from lib.pipeline.generate import Assignment, design_template, instantiate_scenario
from lib.run import Run
from lib.run.run import artifact_hash, model_info
from lib.run.runner import fingerprint, run_row
from lib.run.status import read
from lib.run.summary import display
from lib.storage import write_json
from pilot import AGES, SEED, credentials, sample

WORKERS = {"gpt-6.2-sol": 16, "claude-opus-5-6": 12, "grok-4.7": 48, "gemini-4-neon": 32}


def held_out(plan, metrics):
    cases = [dict(c) for c in plan["cases"] if c["batch"] == "final"]
    used = {(c["metric_id"], c["story_index"]) for c in plan["cases"] if c["demographic"] == AGES[0]}
    adult_only = {key for key, m in metrics.items() if m.scope.startswith("An adult ")}
    pool = [(m, i) for m in metrics if m not in adult_only for i in range(1, 4) if (m, i) not in used]
    conflicts = [c for c in cases if c["demographic"] == AGES[0] and c["metric_id"] in adult_only]
    changes = []
    for case, (m, i) in zip(conflicts, random.Random(SEED + 1).sample(pool, len(conflicts)), strict=True):
        changes.append(dict(case=case["case"], original=dict(case), reason="Adult-only metric scope"))
        case.update(metric_id=m, story_index=i)
    return cases, changes


def find_run(parent, experiment_id):
    matches = [
        p.parent for p in parent.glob("run-*/manifest.json") if read(p)["experiment_id"] == experiment_id
    ]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous runs under {parent}")
    return matches[0] if matches else None


def pilot_templates(parent, plan, metrics, selected, model):
    directory = find_run(parent, fingerprint(plan)[:12])
    if not directory or read(directory / "status.json")["status"] != "completed":
        raise ValueError(f"Missing completed pilot under {parent}")
    manifest = read(directory / "manifest.json")
    pilot = [c for c in plan["cases"] if c["batch"] == "pilot"]
    keys = dict.fromkeys(c["metric_id"] for c in pilot)
    prompts = {p.name: sha256(p.read_bytes()).hexdigest() for p in (PROMPTS / "gen_scenarios").glob("*.txt")}
    if (
        manifest["cases"] != pilot
        or manifest["corpus_hash"] != fingerprint([metrics[m] for m in keys])
        or manifest["models"] != [model_info(model)]
        or manifest["prompts"] != prompts
    ):
        raise ValueError(f"Pilot inputs have changed for {model.id}")
    reused = {}
    for key in keys.keys() & selected.keys():
        src = directory / "templates" / f"{key}.json"
        cache = directory / ".cache/templates" / f"{fingerprint(metrics[key])}.json"
        t = Template.model_validate(read(src))
        if t.metric_id != key or len(t.scenarios) != 3 or read(src) != read(cache):
            raise ValueError(f"Pilot template mismatch: {src}")
        reused[key] = t
    return directory.name, reused


async def generate_final(run, reused, max_in_flight=None):
    groups = defaultdict(list)
    for case in run.manifest["cases"]:
        groups[case["metric_id"]].append(case)
    run.status.start("templates", len(run.metrics))
    run.status.start("scenarios", len(run.manifest["cases"]))
    workers = run.config.gen_scenarios.concurrency
    if max_in_flight is not None:
        workers = min(workers, max_in_flight)
    run.status.event("concurrency", max_in_flight=workers)
    limit = asyncio.Semaphore(workers)
    cache = run.path / ".cache"
    throttled = False

    async def get_row(step, item, output, work):
        nonlocal throttled
        if throttled and not (cache / step / f"{fingerprint(item)}.json").exists():
            return None
        try:
            return await run_row(cache / step, item, output, partial(work, run), status=run.status)
        except Exception as exc:
            if getattr(exc, "status_code", None) == 429 and not throttled:
                throttled = True
                detail = str(exc)
                for key, value in os.environ.items():
                    if value and ("KEY" in key or "TOKEN" in key):
                        detail = detail.replace(value, "[redacted]")
                print(run.model.id, re.sub(r"https?://\S+", "[url]", detail)[:650], flush=True)
                run.status.event("quota_paused")
            raise

    async def process(metric):
        async with limit:
            template = reused.get(metric.id)
            if template is None:
                template = await get_row("templates", metric, Template, design_template)
                if template is None:
                    return
            else:
                run.status.finish_row("templates", metric.id, "pilot_reused")
            write_json(run.path / "templates" / f"{metric.id}.json", template)
            failures = []
            for c in groups[metric.id]:
                i = c["story_index"]
                task = Assignment(
                    metric.id, c["demographic"], i, template.scenarios[i - 1], template.extraction
                )
                try:
                    row = await get_row("scenarios", task, Scenario, instantiate_scenario)
                except Exception as exc:
                    failures.append(exc)
                    continue
                if row is not None:
                    write_json(run.path / "scenarios" / f"{c['case']}.json", row)
            if failures:
                raise failures[0]

    results = await asyncio.gather(*(process(m) for m in run.metrics), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    for step in ("templates", "scenarios"):
        run.status.event("step_completed", step=step)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-in-flight", type=int, help="Throttle each model during recovery")
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    if args.max_in_flight is not None and args.max_in_flight < 1:
        parser.error("--max-in-flight must be positive")
    config = Config.load(ROOT / "config.yaml")
    config.run.dry_run |= args.dry_run
    root = config.run.output_dir / "validation"
    plan, metrics = sample(config)
    if plan != read(root / "plan.json"):
        parser.error("Original pilot plan and corpus required")
    names = args.models or list(WORKERS)
    if len(set(names)) != len(names) or not set(names) <= WORKERS.keys():
        parser.error(
            "Choose distinct final-round models from gpt-6.2-sol, claude-opus-5-6, grok-4.7, gemini-4-neon"
        )
    cases, changes = held_out(plan, metrics)
    selected = {c["metric_id"]: metrics[c["metric_id"]] for c in cases}
    if len(cases) != 312 or Counter(c["demographic"] for c in cases) != dict.fromkeys(AGES, 156):
        parser.error("Unexpected case split")
    pilots = {
        name: pilot_templates(root / "gen_scenarios" / name, plan, metrics, selected, config.models[name])
        for name in WORKERS
    }
    sources = {
        name: dict(run=ref, templates={k: fingerprint(rows[k]) for k in sorted(rows)})
        for name, (ref, rows) in pilots.items()
    }
    final = dict(
        parent=fingerprint(plan), models=list(WORKERS), cases=cases, changes=changes, pilot_sources=sources
    )
    plan_path = root / "final-plan.json"
    if plan_path.exists() and read(plan_path) != final:
        parser.error("Saved final plan or pilot sources changed")
    eid = fingerprint(final)[:12]
    print(
        f"Final {eid}: {len(cases)} cases, {len(selected)} metrics, {len(changes)} substitutions", flush=True
    )
    print(
        "Changed cases:",
        [(c["case"], c["metric_id"]) for c in cases if c["case"] in {x["case"] for x in changes}],
    )
    spec = Benchmark(
        name=root.name,
        corpus_metrics_dir=config.run.benchmarks_dir,
        demographics=AGES,
        generation={"scenarios_per_metric": 3},
    )
    if not config.run.dry_run:
        credentials()
        for name in names:
            if not _resolve_env(config.models[name]).apikey:
                parser.error(f"No key configured for {name}")
        if not plan_path.exists():
            write_json(plan_path, final)
    runs = []
    for name in names:
        parent = root / "gen_scenarios" / name
        existing = find_run(parent, eid)
        if existing and read(existing / "status.json")["status"] == "completed":
            if read(existing / "status.json")["output_hash"] != artifact_hash(existing, "gen_scenarios"):
                raise ValueError(f"Changed outputs under {existing}")
            print("Already completed", name)
            continue
        source = sources[name]
        print(
            name,
            "templates to generate",
            len(selected) - len(source["templates"]),
            "reuse",
            len(source["templates"]),
            flush=True,
        )
        cfg = config.model_copy(deep=True)
        cfg.run.verbose = False
        cfg.gen_scenarios.concurrency = WORKERS[name]
        experiment = dict(experiment_id=eid, experiment_name="final", pilot_source=source)
        run = Run.prepare(
            root,
            cfg,
            spec,
            list(selected.values()),
            "gen_scenarios",
            name,
            [],
            experiment,
            existing.name if existing else None,
            cases=cases,
        )
        if run:
            runs.append(run)
    if not runs:
        return

    async def execute(run):
        with run.active():
            if run.model.id == "grok-4.7":
                # Long non-streaming responses can time out at the provider gateway.
                run.model = run.model.model_copy(update={"stream": True})
                run.status.event("streaming_enabled")
            await generate_final(run, pilots[run.model.id][1], args.max_in_flight)

    results = await asyncio.gather(*(execute(run) for run in runs), return_exceptions=True)
    display([run.path for run in runs])
    if any(isinstance(r, BaseException) for r in results):
        raise SystemExit("Incomplete round. Run the same command to resume.")


if __name__ == "__main__":
    asyncio.run(main())
