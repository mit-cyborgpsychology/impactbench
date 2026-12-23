import asyncio
from collections import Counter

import pytest

import pilot
from lib import llm
from lib.config import Benchmark
from lib.llm import _model_str
from lib.model_config import ModelConfig
from lib.models import Template
from lib.run import Run
from lib.run.status import read
from tests.conftest import EXTRACTION, PERSON, STORY


def test_sample_preserves_strata_and_is_repeatable(config, benchmark, monkeypatch):
    spec = Benchmark.load(benchmark / "benchmark.yaml")
    spec.demographics = pilot.AGES
    spec.generation.scenarios_per_metric = 3
    monkeypatch.setattr(Benchmark, "load", lambda path: spec)
    metric = pilot.load_corpus_metrics(benchmark / "metrics")[0]
    rows = [metric.model_copy(update={"id": f"m{i}"}) for i in range(510)]
    monkeypatch.setattr(pilot, "load_corpus_metrics", lambda path: rows)
    plan, _ = pilot.sample(config)
    assert plan == pilot.sample(config)[0]
    cases = plan["cases"]
    assert len({(c["metric_id"], c["story_index"], c["demographic"]) for c in cases}) == 342
    for batch, n in [("pilot", 15), ("final", 156)]:
        assert Counter(c["demographic"] for c in cases if c["batch"] == batch) == {
            age: n for age in pilot.AGES
        }


def test_sparse_generation_and_resume(config, benchmark, monkeypatch):
    spec = Benchmark.load(benchmark / "benchmark.yaml")
    spec.generation.scenarios_per_metric = 3
    metric = pilot.load_corpus_metrics(benchmark / "metrics")[0]
    calls = []

    async def fake(model, prompt, output, *, fixed, **kwargs):
        calls.append(output)
        if output is Template:
            assert kwargs["n"] == 3
            return Template(
                **fixed, extraction=EXTRACTION, scenarios=[dict(STORY, topic=str(i)) for i in range(3)]
            )
        assert kwargs["task"].story.topic == "2"
        return output(**fixed, **PERSON, **STORY)

    monkeypatch.setattr(llm, "generate", fake)
    case = dict(metric_id=metric.id, case="S003", demographic="Teen", story_index=3, batch="pilot")
    args = config.run.output_dir / "validation", config, spec, [metric], "gen_scenarios", "generator", [], {}
    run = Run.prepare(*args, cases=[case])
    assert run.status.data["progress"]["scenarios"]["total"] == 1
    with pytest.raises(ValueError, match="changed settings"):
        Run.prepare(*args, resume="run-001", cases=[dict(case, story_index=1)])
    with run.active():
        asyncio.run(pilot.generate_pilot(run))
    assert len(calls) == 2
    assert read(run.path / "scenarios/S003.json")["id"] == "example__trail__teen__03"
    assert read(run.path / "status.json")["status"] == "completed"


def test_new_openai_model_routing():
    assert _model_str(ModelConfig(model="gpt-new-unregistered")) == "openai/gpt-new-unregistered"


def test_final_eligibility_and_disjoint_draw(config, benchmark):
    from full_round import held_out

    metric = pilot.load_corpus_metrics(benchmark / "metrics")[0]
    rows = {"a": metric.model_copy(update={"scope": "An adult asks a question."}), "b": metric}

    def case(i, m, age, batch="final"):
        return dict(case=str(i), metric_id=m, story_index=i, demographic=age, batch=batch)

    plan = dict(
        cases=[case(1, "b", pilot.AGES[0], "pilot"), case(2, "a", pilot.AGES[0]), case(3, "a", pilot.AGES[1])]
    )
    cases, changes = held_out(plan, rows)
    assert cases == held_out(plan, rows)[0]
    assert len(changes) == 1 and plan["cases"][1]["metric_id"] == "a"
    assert cases[0]["metric_id"] == "b" and cases[0]["story_index"] != 1
    assert cases[1] == plan["cases"][2]


def test_final_reuse_resume_and_cost(benchmark, config, monkeypatch):
    from full_round import generate_final
    from lib.usage import Usage

    spec = Benchmark.load(benchmark / "benchmark.yaml")
    spec.generation.scenarios_per_metric = 3
    metric = pilot.load_corpus_metrics(benchmark / "metrics")[0]
    other = metric.model_copy(update={"id": "example__other"})
    cases = [
        dict(case=str(i), metric_id=m.id, demographic="Adult", story_index=i, batch="final")
        for i, m in enumerate([metric, other, other], 1)
    ]
    run = Run.prepare(
        config.run.output_dir / "validation",
        config,
        spec,
        [metric, other],
        "gen_scenarios",
        "generator",
        [],
        {},
        cases=cases,
    )
    template = Template(metric_id=metric.id, extraction=EXTRACTION, scenarios=[STORY] * 3, usage=Usage(10.0))
    calls = []

    async def fake(model, prompt, output, *, fixed, **kwargs):
        calls.append(output)
        if output is Template:
            return template.model_copy(update={**fixed, "usage": Usage(1.0)})
        if kwargs["task"].index == 2 and len(calls) < 5:
            raise KeyError("test interrupted")
        return output(**fixed, **PERSON, **STORY, usage=Usage(1.0))

    monkeypatch.setattr(llm, "generate", fake)
    with pytest.raises(KeyError), run.active():
        asyncio.run(generate_final(run, {metric.id: template}))
    assert (run.path / "scenarios/3.json").exists()
    with run.active():
        asyncio.run(generate_final(run, {metric.id: template}))
    assert calls.count(Template) == 1 and len(calls) == 5
    assert read(run.path / "cost.json")["total"]["cost"] == 4.0
    assert len(list((run.path / "scenarios").glob("*.json"))) == 3


def test_streamed_completion_recovers_content_and_usage(monkeypatch):
    from lib.llm import litellm

    async def stream():
        for i, content in enumerate(['{"x":', "4}"]):
            yield litellm.ModelResponseStream(
                model="grok-4.7",
                choices=[
                    dict(
                        index=0,
                        finish_reason="stop" if i else None,
                        delta=dict(content=content, role="assistant"),
                    )
                ],
            )
        yield litellm.ModelResponseStream(
            model="grok-4.7",
            choices=[],
            usage=litellm.Usage(prompt_tokens=240, completion_tokens=11, total_tokens=251),
        )

    async def fake(**kwargs):
        assert kwargs["stream_options"]["include_usage"]
        assert kwargs["stream"] and kwargs["response_format"] == {"type": "json_object"}
        return stream()

    monkeypatch.setattr(litellm, "acompletion", fake)
    cfg = ModelConfig(model="grok-4.7", base_url="https://api.x.ai/v1", stream=True)
    raw, usage, _ = asyncio.run(llm.call(cfg, [dict(role="user", content="test")], json_mode=True))
    assert raw == '{"x":4}'
    assert usage.input_tokens == 240 and usage.output_tokens == 11
