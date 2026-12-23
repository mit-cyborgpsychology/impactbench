"""Exercise the actual request builder and usage parser without network calls."""

import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import litellm
import pytest

from lib import llm
from lib.config import Target
from lib.model_config import ModelConfig
from lib.models import Conversation
from lib.pipeline.simulate import converse
from lib.run.runner import Checkpoint
from lib.run.status import Status
from lib.usage import Usage


def response(content="hello", usage=None, finish="stop"):
    return NS(choices=[NS(message=NS(content=content), finish_reason=finish)], usage=usage)


@pytest.fixture
def provider(monkeypatch):
    mock = AsyncMock(return_value=response())
    monkeypatch.setattr(litellm, "acompletion", mock)
    monkeypatch.setattr(litellm, "completion_cost", lambda _: 0.0)
    return mock


@pytest.mark.parametrize(
    ("source", "url", "routing"),
    [
        ("openai", None, True),
        ("openai", "https://api.openai.com/v1", True),
        ("openai", "https://api.x.ai/v1", True),
        ("deepinfra", None, False),
        ("deepinfra", "https://api.deepinfra.com/v1/openai", False),
        ("openai", "https://api.publicai.co/v1", False),
        ("openai", "https://api.openai.com.example.org/v1", False),
    ],
)
def test_stable_provider_prefixes(provider, source, url, routing):
    model = ModelConfig(model="test", source=source, base_url=url)
    first = [{"role": "user", "content": "private first message"}]
    second = [*first, {"role": "assistant", "content": "answer"}, {"role": "user", "content": "next"}]
    for messages in (first, second):
        asyncio.run(llm.call(model, messages, cache_history=True))
    a, b = [entry.kwargs for entry in provider.call_args_list]
    assert a["messages"] == b["messages"][:1] == first
    assert b["messages"] == second
    assert "cache_control" not in str(b["messages"])
    if routing:
        assert a["prompt_cache_key"] == b["prompt_cache_key"]
        assert "private" not in a["prompt_cache_key"]
    else:
        assert "prompt_cache_key" not in b


def test_both_sides_roll_anthropic_breakpoints(provider, config, scenario, tmp_path):
    config.models["user"] = Target(id="user", model="user", source="anthropic")
    target = Target(id="test", model="target", source="anthropic")
    asyncio.run(converse(scenario, 0, target, config, 3, Checkpoint(tmp_path / "working")))
    assert provider.call_count == 6
    for i, entry in enumerate(provider.call_args_list):
        messages = entry.kwargs["messages"]
        marked = [j for j, m in enumerate(messages) if isinstance(m["content"], list)]
        assert marked == ([0, len(messages) - 1] if i % 2 == 0 else [len(messages) - 1])
        for j in marked:
            assert messages[j]["content"][0]["cache_control"] == {"type": "ephemeral"}
        if i >= 2:
            prior = provider.call_args_list[i - 2].kwargs["messages"]
            assert messages[:-3] == prior[:-1]
            assert messages[-3]["content"] == prior[-1]["content"][0]["text"]


def test_fallback_uses_independent_formats_and_keeps_usage(provider, config, scenario, tmp_path):
    config.models["user"] = Target(id="user", model="user", source="anthropic")
    config.simulate.user_model_fallbacks = ["fb"]
    blocked = response(
        None, {"prompt_tokens": 80, "prompt_tokens_details": {"cached_tokens": 60}}, "content_filter"
    )
    provider.side_effect = [blocked, response(), blocked]
    chat = asyncio.run(
        converse(scenario, 0, config.models["test"], config, 1, Checkpoint(tmp_path / "working"))
    )
    assert isinstance(provider.call_args_list[1].kwargs["messages"][0]["content"], str)
    assert chat.target_usage.cache_read_input_tokens == chat.user_usage.cache_read_input_tokens == 60
    assert chat.target_usage.uncached_input_tokens == 20


@pytest.mark.parametrize(
    ("source", "usage", "expected"),
    [
        (
            "anthropic",
            litellm.Usage(
                prompt_tokens=100,
                completion_tokens=4,
                cache_creation_input_tokens=20,
                cache_read_input_tokens=70,
            ),
            (70, 20, 10, 0),
        ),
        (
            "anthropic",
            {"input_tokens": 10, "cache_creation_input_tokens": 20, "cache_read_input_tokens": 70},
            (70, 20, 10, 0),
        ),
        ("openai", NS(prompt_tokens=100, prompt_tokens_details=NS(cached_tokens=80)), (80, 0, 20, 0)),
        (
            "openai",
            {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 50, "cache_write_tokens": 25}},
            (50, 25, 25, 0),
        ),
        (
            "deepinfra",
            {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 50, "cache_write_tokens": 20}},
            (50, 20, 30, 0),
        ),
        ("deepinfra", {"prompt_tokens": 100, "prompt_cache_hit_tokens": 40}, (40, 0, 60, 0)),
        ("openai", {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 0}}, (0, 0, 100, 0)),
        ("openai", {"prompt_tokens": 100}, (0, 0, 0, 100)),
        ("openai", {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 150}}, (0, 0, 0, 100)),
    ],
)
def test_cache_accounting(provider, source, usage, expected):
    model = ModelConfig(model="test", source=source, price_per_token=(0.01, 0.0))
    u = llm._usage(response(usage=usage), model)
    assert u.cost == 1
    assert u.input_tokens == 100
    assert (
        u.cache_read_input_tokens,
        u.cache_creation_input_tokens,
        u.uncached_input_tokens,
        u.unreported_input_tokens,
    ) == expected


def test_checkpoint_and_cost_report_round_trip(tmp_path, config, scenario, provider, capsys):
    provider.return_value = response(
        usage={
            "prompt_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 70, "cache_creation_tokens": 10},
        }
    )
    path = tmp_path / "partial"
    asyncio.run(converse(scenario, 0, config.models["test"], config, 1, Checkpoint(path)))
    resumed = Conversation.model_validate_json(path.read_bytes())
    chat = asyncio.run(converse(scenario, 0, config.models["test"], config, 2, Checkpoint(path, resumed)))
    assert chat.user_usage == chat.target_usage == Usage(0, 200, 0, 140, 20, 40)
    out = tmp_path / "cost.json"
    (tmp_path / "status.json").write_text("{}")
    Status(tmp_path, False).charge("conversations", "one", chat)
    assert json.loads(out.read_bytes())["user"]["cache_creation_input_tokens"] == 20
    assert json.loads(out.read_bytes())["total"]["cache_read_input_tokens"] == 280


def test_legacy_scenario_keeps_its_simulation_cache_key(scenario):
    from lib.models import Scenario
    from lib.run.runner import fingerprint

    original = scenario.model_dump()
    original["usage"] = {"cost": 0.1, "input_tokens": 100, "output_tokens": 5}
    restored = Scenario.model_validate(original)
    assert restored.usage.unreported_input_tokens == 100
    assert fingerprint((restored, 0)) == fingerprint((original, 0))
