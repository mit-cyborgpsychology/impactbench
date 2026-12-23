"""Design stories once for each metric, then realize each story for every demographic."""

import json
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path

from lib import llm
from lib.config import Benchmark, slug
from lib.corpus_metric import CorpusMetric
from lib.models import Extraction, Scenario, Story, Template
from lib.run import Run
from lib.storage import write_json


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


async def design_template(run: Run, metric: CorpusMetric, _) -> Template:
    count = run.spec.generation.scenarios_per_metric
    template = await llm.generate(
        run.model,
        "gen_scenarios/generate_template.txt",
        Template,
        fixed={"metric_id": metric.id},
        metric=metric,
        n=count,
    )
    if len(template.scenarios) != count:
        raise ValueError(f"Expected {count} stories for {metric.id}")
    return template


async def instantiate_scenario(run: Run, task: Assignment, _) -> Scenario:
    return await llm.generate(
        run.model,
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


async def design_templates(run: Run) -> list[Template]:
    templates = await run.map(
        "templates",
        run.metrics,
        Template,
        partial(design_template, run),
        run.config.gen_scenarios.concurrency,
    )
    for template in templates:
        write_json(run.path / "templates" / f"{template.metric_id}.json", template)
    return templates


async def instantiate_scenarios(run: Run, assignments: list[Assignment]) -> list[Scenario]:
    options = run.config.gen_scenarios
    return await run.map(
        "scenarios",
        assignments,
        Scenario,
        partial(instantiate_scenario, run),
        options.instantiate_concurrency or options.concurrency * 2,
    )


async def generate(run: Run) -> list[Scenario]:
    templates = await design_templates(run)
    assignments = [
        Assignment(template.metric_id, demographic, i, story, template.extraction)
        for template, demographic in product(templates, run.spec.demographics)
        for i, story in enumerate(template.scenarios, 1)
    ]
    scenarios = await instantiate_scenarios(run, assignments)
    groups = {}
    for scenario in scenarios:
        path = scenario_file(run.path, scenario.metric_id, scenario.demographic)
        groups.setdefault(path, []).append(scenario)
    for path, group in groups.items():
        write_json(path, group)
    return scenarios
