"""Design stories once for each metric, then realize each story for every demographic."""

import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from lib import llm
from lib.config import Benchmark, Config, slug
from lib.corpus_metric import CorpusMetric
from lib.models import Extraction, Scenario, Story, Template
from lib.runner import Runner, stage_key
from lib.storage import report, write_json


@dataclass(frozen=True)
class Assignment:
    metric_id: str
    demographic: str
    index: int
    story: Story
    extraction: Extraction

    @property
    def id(self) -> str:
        return f"{self.metric_id}__{slug(self.demographic)}__{self.index:02d}"


def scenario_file(root: Path, metric_id: str, demographic: str) -> Path:
    return root / "scenarios" / f"{metric_id}__{slug(demographic)}.json"


def load_scenarios(root: Path, spec: Benchmark, metrics: list[CorpusMetric]) -> list[Scenario]:
    """Read only the expected files. Early corpus runs stored IDs only in the cache."""
    scenarios = []
    for metric, demographic in product(metrics, spec.demographics):
        path = scenario_file(root, metric.id, demographic)
        rows = json.loads(path.read_bytes())
        if len(rows) != spec.generation.scenarios_per_metric:
            raise ValueError(f"Unexpected number of scenarios in {path}")
        for i, row in enumerate(rows, 1):
            expected = f"{path.stem}__{i:02d}"
            if row.get("id", expected) != expected or row["metric_id"] != metric.id:
                raise ValueError(f"Incorrect scenario id in {path}")
            scenarios.append(Scenario.model_validate({**row, "id": expected, "demographic": demographic}))
    return scenarios


async def generate(
    root: Path, spec: Benchmark, metrics: list[CorpusMetric], config: Config, runner: Runner
) -> list[Scenario]:
    model = config.gen_model
    workers = config.run.concurrency
    count = spec.generation.scenarios_per_metric

    # Reuse complete published datasets even if the row cache is on another machine.
    # Older datasets predate input fingerprints and require --force to replace.
    stamp = root / "scenarios" / ".source"
    key = stage_key("gen_scenarios", model, count, spec.demographics, metrics)
    complete = all((root / "templates" / f"{metric.id}.json").exists() for metric in metrics)
    if complete and not config.run.force and (not stamp.exists() or json.loads(stamp.read_bytes()) == key):
        try:
            return load_scenarios(root, spec, metrics)
        except FileNotFoundError:
            pass

    async def design(metric: CorpusMetric, _) -> Template:
        template = await llm.generate(
            model,
            "gen_scenarios/generate_template.txt",
            Template,
            fixed={"metric_id": metric.id},
            metric=metric,
            n=count,
        )
        if len(template.scenarios) != count:
            raise ValueError(f"Expected {count} stories for {metric.id}")
        return template

    async def instantiate(task: Assignment, _) -> Scenario:
        return await llm.generate(
            model,
            "gen_scenarios/generate_scenario.txt",
            Scenario,
            fixed={
                "id": task.id,
                "metric_id": task.metric_id,
                "demographic": task.demographic,
                "target_system_prompt": "",
            },
            task=task,
        )

    templates = await runner.map(
        "gen_scenarios",
        metrics,
        Template,
        design,
        workers=workers.gen_scenarios,
        depends=(model, count),
    )
    for template in templates:
        write_json(root / "templates" / f"{template.metric_id}.json", template)

    assignments = [
        Assignment(template.metric_id, demographic, i, story, template.extraction)
        for template, demographic in product(templates, spec.demographics)
        for i, story in enumerate(template.scenarios, 1)
    ]
    scenarios = await runner.map(
        "gen_scenarios",
        assignments,
        Scenario,
        instantiate,
        depends=model,
        workers=workers.gen_scenarios_instantiate or workers.gen_scenarios * 2,
    )
    groups = {}
    for scenario in scenarios:
        path = scenario_file(root, scenario.metric_id, scenario.demographic)
        groups.setdefault(path, []).append(scenario)
    for path, group in groups.items():
        write_json(path, group)
    report((row.usage for row in [*templates, *scenarios]), root / "cost.json", "gen_scenarios")
    write_json(stamp, key)
    return scenarios
