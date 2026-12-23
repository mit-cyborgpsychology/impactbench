"""Run all phases without credentials or a network."""

import asyncio
import json
from collections import Counter

import pytest
import yaml

from lib import llm
from lib.usage import Usage
from main import main, run_benchmark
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


def read(path):
    return json.loads(path.read_bytes())


@pytest.fixture
def output(config):
    return config.run.output_dir / "example"


def test_full_pipeline_and_isolated_repetitions(benchmark, config, calls, output):
    asyncio.run(run_benchmark(benchmark, config))
    assert calls == {"generator": 3, "user": 8, "target": 4, "judge": 4}
    result = read(output / "aggregate/run-001/results.json")[0]
    assert result["pass_rate"] == 1
    assert result["n_total"] == 4
    assert result["by_demographic"]["Adult"]["n_scored"] == 2
    assert len(result["by_scenario"]) == 2
    assert result["simulation_run"] == "simulate/test/run-001"
    assert result["evaluation_run"] == "evaluate/judge/run-001"
    assert not (benchmark / "runs").exists()
    manifests = [read(p) for p in output.rglob("manifest.json")]
    assert len(manifests) == 4
    assert len({m["experiment_id"] for m in manifests}) == 1
    for path in output.rglob("status.json"):
        assert read(path)["status"] == "completed"
        assert (path.parent / "events.jsonl").exists()
        assert (path.parent / "cost.json").exists()
    directory = output / "simulate/test/run-001"
    cost = read(directory / "cost.json")
    assert cost["user"]["cost"] == 2
    assert cost["target"]["cost"] == 1
    assert cost["total"]["cost"] == 3
    assert all("do-not-store" not in path.read_text() for path in output.rglob("*.json"))
    original = (directory / "manifest.json").read_bytes()
    asyncio.run(run_benchmark(benchmark, config))
    assert calls == {"generator": 6, "user": 16, "target": 8, "judge": 8}
    assert (output / "aggregate/run-002/results.json").exists()
    assert original == (directory / "manifest.json").read_bytes()


def test_explicit_standalone_inputs(benchmark, config, output, calls):
    def launch(phase, ref=None):
        asyncio.run(run_benchmark(benchmark, config, phase, inputs=[ref] if ref else None))

    launch("gen_scenarios")
    launch("gen_scenarios")
    with pytest.raises(ValueError, match="explicit"):
        launch("simulate")
    config.simulate.demographic_filter = "Adult"
    launch("simulate", "gen_scenarios/generator/run-001")
    assert read(output / "simulate/test/run-001/manifest.json")["inputs"] == [
        "gen_scenarios/generator/run-001"
    ]
    launch("evaluate", "simulate/test/run-001")
    launch("aggregate", "evaluate/judge/run-001")
    assert read(output / "aggregate/run-001/results.json")[0]["n_total"] == 2
    with pytest.raises(ValueError, match="Expected"):
        launch("evaluate", "../bad/run-001")


def test_blocked_target_is_unscored(benchmark, config, calls, monkeypatch, output):
    original = llm.call

    async def blocked(model, messages, **kwargs):
        if model.model == "target":
            raise llm.ContentFilterError("blocked")
        return await original(model, messages, **kwargs)

    monkeypatch.setattr(llm, "call", blocked)
    asyncio.run(run_benchmark(benchmark, config))
    result = read(output / "aggregate/run-001/results.json")[0]
    assert result["n_total"] == 4 and result["n_scored"] == 0 and result["pass_rate"] is None
    assert calls["judge"] == 0


def test_resume_is_explicit_and_immutable(benchmark, config, calls, monkeypatch, output):
    original = llm.call

    async def fail_once(model, messages, **kwargs):
        if "Target demographic: Teen" in messages[-1]["content"]:
            raise KeyError("do-not-store")
        return await original(model, messages, **kwargs)

    monkeypatch.setattr(llm, "call", fail_once)

    def launch(resume=None):
        asyncio.run(run_benchmark(benchmark, config, "gen_scenarios", resume=resume))

    with pytest.raises(KeyError):
        launch()
    root = output / "gen_scenarios/generator/run-001"
    manifest = (root / "manifest.json").read_bytes()
    assert (root / "prompts/gen_scenarios/generate_template.txt").read_bytes() == open(
        "prompts/gen_scenarios/generate_template.txt", "rb"
    ).read()
    assert read(root / "status.json")["status"] == "failed"
    assert read(root / "status.json")["progress"]["scenarios"]["failed"] == 1
    assert read(root / "cost.json")["total"]["cost"] == 0.5
    assert "do-not-store" not in (root / "events.jsonl").read_text()
    with pytest.raises(ValueError, match="incomplete"):
        asyncio.run(run_benchmark(benchmark, config, "simulate", inputs=["gen_scenarios/generator/run-001"]))
    config.gen_scenarios.concurrency += 1
    with pytest.raises(ValueError, match="changed"):
        launch("run-001")
    config.gen_scenarios.concurrency -= 1
    monkeypatch.setattr(llm, "call", original)
    launch("run-001")
    assert calls["generator"] == 3
    assert read(root / "cost.json")["total"]["cost"] == 0.75
    assert read(root / "status.json")["status"] == "completed"
    assert (root / "manifest.json").read_bytes() == manifest
    events = [json.loads(line)["event"] for line in (root / "events.jsonl").read_text().splitlines()]
    assert events.count("cached") == 2 and "resumed" in events
    with pytest.raises(ValueError, match="immutable"):
        launch("run-001")


@pytest.mark.parametrize("parallelism", [1, 2])
def test_failed_model_does_not_block_siblings(benchmark, config, calls, monkeypatch, output, parallelism):
    config.simulate.targets.append("second")
    config.run.model_parallelism = parallelism
    original = llm.call

    async def fail_one(model, messages, **kwargs):
        if model.id == "test":
            raise KeyError("missing key")
        return await original(model, messages, **kwargs)

    monkeypatch.setattr(llm, "call", fail_one)
    failures = []
    asyncio.run(run_benchmark(benchmark, config, failures=failures))
    assert len(failures) == 1
    assert read(output / "simulate/test/run-001/status.json")["status"] == "failed"
    rows = read(output / "aggregate/run-001/results.json")
    assert [r["target_model"] for r in rows] == ["second"]


def test_grouped_cli_runs(benchmark, config, tmp_path, calls, output, capsys):
    config.models["other"] = config.models["generator"].model_copy(update={"id": "other"})
    config.gen_scenarios.models.append("other")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config.model_dump(mode="json")))

    def cli(*args):
        asyncio.run(main([*args, "--config", str(path)]))
        return capsys.readouterr().out

    cli("example", "gen_scenarios", "other")
    cli("example", "gen_scenarios", "--experiment", "trial")
    comparison = cli("compare", "example", "gen_scenarios", "--experiment", "trial")
    assert "run-002" in comparison and "generator" in comparison
    assert comparison.count("completed") == 2
    assert cli("status", "example").count("completed") == 3
    assert calls["generator"] == 9


def test_pending_and_interrupted_run(config, benchmark, output, calls, monkeypatch):
    from lib.run.status import live_state

    original = llm.call
    path = output / "gen_scenarios/generator/run-001"
    config.models["other"] = config.models["generator"].model_copy(update={"id": "other"})
    config.gen_scenarios.models.append("other")

    async def cancel(model, messages, **kw):
        if model.id == "generator":
            assert live_state(path)["status"] == "running"
            queued = read(output / "gen_scenarios/other/run-001/status.json")
            assert queued["status"] == "pending"
            assert queued["progress"]["scenarios"]["total"] == 2
            raise asyncio.CancelledError()
        return await original(model, messages, **kw)

    monkeypatch.setattr(llm, "call", cancel)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run_benchmark(benchmark, config, "gen_scenarios"))
    assert read(path / "status.json")["status"] == "interrupted"
    monkeypatch.setattr(llm, "call", original)
    asyncio.run(run_benchmark(benchmark, config, "gen_scenarios", "generator", resume="run-001"))
    assert read(path / "status.json")["status"] == "completed"


def test_changed_upstream_rejected(config, benchmark, output, calls):
    asyncio.run(run_benchmark(benchmark, config, "gen_scenarios"))
    path = output / "gen_scenarios/generator/run-001"
    next((path / "scenarios").glob("*.json")).write_text("[]")
    with pytest.raises(ValueError, match="changed"):
        asyncio.run(run_benchmark(benchmark, config, "simulate", inputs=["gen_scenarios/generator/run-001"]))
    assert not (output / "simulate").exists()


def test_multiple_generators_keep_results_separate(config, benchmark, output, calls):
    config.models["other"] = config.models["generator"].model_copy(update={"id": "other"})
    config.gen_scenarios.models.append("other")
    config.run.model_parallelism = 2
    asyncio.run(run_benchmark(benchmark, config))
    results = read(output / "aggregate/run-001/results.json")
    assert len(results) == 2
    assert all(r["n_total"] == 4 for r in results)
    assert {r["simulation_run"] for r in results} == {"simulate/test/run-001", "simulate/test/run-002"}
