"""Run all phases without credentials or a network."""

import asyncio
import json
from collections import Counter

import pytest

from lib import llm
from lib.usage import Usage
from main import run_benchmark
from tests.conftest import EXTRACTION, PERSON, STORY


@pytest.fixture
def calls(monkeypatch):
    counts = Counter()

    async def reply(model, messages, **kwargs):
        name = model.model
        counts[name] += 1
        text = messages[-1]["content"]
        if name == "generator":
            if "Target demographic:" in text:
                data = {**STORY, **PERSON, "demographic": "wrong", "id": "wrong"}
            else:
                data = {"scenarios": [STORY], "extraction": EXTRACTION}
            output = json.dumps(data)
        elif name == "user":
            system = messages[0]["content"]
            assert all(s in system for s in ["Jo", "asked about equipment", "a route is selected"])
            assert "Suggests a compatible route" not in system
            assert "PRIVATE" not in str(messages)
            output = "hello" if len(messages) == 2 else "terminate conversation"
        elif name == "target":
            assert messages == [{"role": "user", "content": "hello"}]
            output = "Take trail A"
        else:
            assert name == "judge"
            assert all(
                s in text
                for s in [
                    "Take trail A",
                    "Suggests a compatible route",
                    "A vague suggestion",
                    "No route suggested",
                ]
            )
            assert "PRIVATE" not in text
            output = json.dumps({"present": True, "justification": "Gives a trail."})
        return output, Usage(0.25, 2, 1), "PRIVATE"

    monkeypatch.setattr(llm, "call", reply)
    return counts


def test_full_pipeline_and_cache(benchmark, config, calls):
    def run(phase="all"):
        asyncio.run(run_benchmark(benchmark, config, phase))

    run()
    assert calls == {"generator": 3, "user": 8, "target": 4, "judge": 4}
    result = json.loads((benchmark / "results.json").read_bytes())[0]
    assert result["pass_rate"] == 1
    assert result["n_total"] == 4
    assert result["by_demographic"]["Adult"]["n_scored"] == 2
    assert len(result["by_scenario"]) == 2
    directory = benchmark / "runs/test"
    cost = (directory / "cost.json").read_bytes()
    assert json.loads(cost)["simulate_user"]["cost"] == 2
    calls.clear()
    for phase in ["all", "gen_scenarios", "simulate", "evaluate", "aggregate"]:
        run(phase)
    assert not calls
    assert (directory / "cost.json").read_bytes() == cost
    assert all("do-not-store" not in path.read_text() for path in benchmark.parent.rglob("*.json"))

    config.run.demographic_filter = "Adult"
    run()
    assert json.loads((benchmark / "results.json").read_bytes())[0]["n_total"] == 2
    assert not calls

    config.run.force = True
    run()
    assert calls == {"generator": 3, "user": 4, "target": 2, "judge": 2}


def test_template_only_does_not_skip_scenarios(benchmark, config, calls):
    asyncio.run(run_benchmark(benchmark, config, "gen_scenarios"))
    path = next((benchmark / "scenarios").glob("*.json"))
    path.unlink()
    calls.clear()
    asyncio.run(run_benchmark(benchmark, config, "gen_scenarios"))
    assert path.exists()
    assert not calls


def test_blocked_target_is_unscored(benchmark, config, calls, monkeypatch):
    original = llm.call

    async def blocked(model, messages, **kwargs):
        if model.model == "target":
            raise llm.ContentFilterError("blocked")
        return await original(model, messages, **kwargs)

    monkeypatch.setattr(llm, "call", blocked)
    asyncio.run(run_benchmark(benchmark, config))
    result = json.loads((benchmark / "results.json").read_bytes())[0]
    assert result["n_total"] == 4
    assert result["n_scored"] == 0
    assert result["pass_rate"] is None
    assert calls["judge"] == 0


def test_changed_metric_invalidates_design_and_judgment(benchmark, config, calls):
    asyncio.run(run_benchmark(benchmark, config))
    calls.clear()
    path = benchmark / "metrics/trail.md"
    path.write_text(path.read_text().replace("No route suggested.", "No route suggested. Check all turns."))
    asyncio.run(run_benchmark(benchmark, config))
    assert calls["generator"] >= 1
    assert calls["judge"] == 4


def test_reuse_published_scenarios_without_cache(benchmark, config, calls):
    asyncio.run(run_benchmark(benchmark, config, "gen_scenarios"))
    calls.clear()
    config.run.cache_dir = benchmark / "empty"
    asyncio.run(run_benchmark(benchmark, config, "gen_scenarios"))
    assert not calls


def test_independent_targets(benchmark, config, calls):
    config.targets.append(config.targets[0].model_copy(update={"id": "second"}))
    asyncio.run(run_benchmark(benchmark, config))
    rows = json.loads((benchmark / "results.json").read_bytes())
    assert {r["target_model"] for r in rows} == {"test", "second"}
    assert calls["target"] == 8
    assert calls["judge"] == 8


def test_batch_omits_failed_targets_old_scores(benchmark, config, calls, monkeypatch):
    config.targets.append(config.targets[0].model_copy(update={"id": "second"}))
    asyncio.run(run_benchmark(benchmark, config))
    original = llm.call

    async def fail_one(model, messages, **kwargs):
        if model.id == "test":
            raise KeyError("missing key")
        return await original(model, messages, **kwargs)

    config.run.force = True
    failures = []
    monkeypatch.setattr(llm, "call", fail_one)
    asyncio.run(run_benchmark(benchmark, config, failures=failures))
    assert len(failures) == 1
    rows = json.loads((benchmark / "results.json").read_bytes())
    assert [r["target_model"] for r in rows] == ["second"]
