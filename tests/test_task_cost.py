"""Check incremental usage, using the same records as a resumed run."""

from types import SimpleNamespace

import pytest

from lib.llm import _usage
from lib.model_config import ModelConfig
from lib.run.status import Status, read
from lib.usage import Usage


@pytest.fixture
def status(tmp_path):
    (tmp_path / "status.json").write_text("{}")
    return Status(tmp_path, False)


def test_incremental_resume_reports_identical_cost(status, tmp_path):
    status.charge("templates", "one", SimpleNamespace(usage=Usage(1, 100, 50)))
    status.charge("templates", "one", SimpleNamespace(usage=Usage(2, 150, 80)))
    status.charge("scenarios", "two", SimpleNamespace(usage=Usage(0.5, 50, 10)))
    full = read(tmp_path / "cost.json")
    assert full["total"]["cost"] == 2.5
    assert full["total"]["input_tokens"] == 200
    again = Status(tmp_path, False)
    again.charge("templates", "one", SimpleNamespace(usage=Usage(2, 150, 80)))
    again.charge("scenarios", "two", SimpleNamespace(usage=Usage(0.5, 50, 10)))
    assert read(tmp_path / "cost.json") == full


def test_empty_cost(status, tmp_path):
    status.save_cost()
    assert read(tmp_path / "cost.json")["total"]["cost"] == 0


def test_cached_pricing_override(monkeypatch):
    monkeypatch.setattr("litellm.completion_cost", lambda response: 0.3355405)
    model = ModelConfig(model="test", price_per_token=(2e-6, 1e-5), cache_price_per_token=(1e-7, 2.5e-6))
    usage = {
        "prompt_tokens": 67917,
        "completion_tokens": 21883,
        "prompt_tokens_details": {"cached_tokens": 10065, "cache_write_tokens": 57747},
    }
    assert _usage(SimpleNamespace(usage=usage), model).cost == pytest.approx(0.364414)
