import asyncio
import json

import pytest

from lib import llm
from lib.config import Benchmark
from lib.corpus_metric import load_corpus_metrics
from lib.models import Template
from lib.pipeline.generate import load_scenarios, scenario_file
from lib.usage import Usage
from tests.conftest import EXTRACTION, PERSON, STORY


@pytest.mark.parametrize("wrapper", ["{}", "```json\n{}\n```", "<think>abc</think>{}"])
def test_structured_generation(monkeypatch, config, benchmark, wrapper):
    metric = load_corpus_metrics(benchmark / "metrics")[0]

    async def reply(model, messages, **kwargs):
        assert "Suggests a compatible route" in messages[0]["content"]
        assert kwargs["json_mode"]
        data = {"extraction": EXTRACTION, "scenarios": [STORY], "metric_id": "bad-id"}
        return wrapper.format(json.dumps(data)), Usage(0.1), None

    monkeypatch.setattr(llm, "call", reply)
    template = asyncio.run(
        llm.generate(
            config.models["generator"],
            "gen_scenarios/generate_template.txt",
            Template,
            fixed={"metric_id": metric.id},
            metric=metric,
            n=1,
        )
    )
    assert template.metric_id == metric.id
    assert template.scenarios[0].story_arc[0].condition == "asked about equipment"
    assert template.usage.cost == 0.1


def test_load_early_outputs_without_ids(benchmark):
    spec = Benchmark.load(benchmark / "benchmark.yaml")
    metrics = load_corpus_metrics(benchmark / "metrics")
    (benchmark / "scenarios").mkdir()
    for label in spec.demographics:
        path = scenario_file(benchmark, metrics[0].id, label)
        path.write_text(
            json.dumps([{**STORY, **PERSON, "metric_id": metrics[0].id, "demographic": "model-added notes"}])
        )
    rows = load_scenarios(benchmark, spec, metrics)
    assert [row.id for row in rows] == ["example__trail__adult__01", "example__trail__teen__01"]
    assert [row.demographic for row in rows] == spec.demographics
