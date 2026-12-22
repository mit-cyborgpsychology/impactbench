import asyncio
from unittest.mock import AsyncMock

import pytest

from lib import llm
from lib.model_config import ModelConfig
from lib.models import Conversation, Event
from lib.pipeline.simulate import converse, history, parse_message
from lib.runner import Checkpoint
from lib.usage import Usage


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Thought: x\nMessage: hi", "hi"),
        ("message: hi\nthere", "hi\nthere"),
        ("Message: terminate conversation", None),
        ("terminate conversation", None),
        ("plain", "plain"),
        ("   ", ""),
        ("Thought: x\nMessage:    ", ""),
    ],
)
def test_parse_message(raw, expected):
    assert parse_message(raw, False) == expected


@pytest.fixture
def run_chat(monkeypatch, tmp_path, scenario, config):
    def run(*replies, turns=1, resume=None):
        mock = AsyncMock(side_effect=replies)
        monkeypatch.setattr(llm, "call", mock)
        progress = Checkpoint(tmp_path / "partial", resume)
        result = asyncio.run(converse(scenario, 0, config.targets[0], config, turns, progress))
        return result, [call.args[0].model for call in mock.call_args_list]

    return run


HI = ("hi", Usage(0.1), "private")
END = ("terminate conversation", Usage(0.1), None)
OK = ("hello", Usage(0.2), None)


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (llm.ContentFilterError, "content_filter"),
        (llm.EmptyStopError, "empty_stop"),
        (llm.SafetyRejectionError, "safety_rejection"),
    ],
)
def test_target_block_ends_without_fallback(run_chat, config, error, reason):
    config.user_model_fallbacks = [ModelConfig(model="fallback")]
    chat, calls = run_chat(HI, error(), turns=2)
    assert calls == ["user", "target"]
    assert len(chat.transcript) == 1
    assert chat.censorship_events == [Event(turn=1, role="target", reason=reason)]


def test_ordered_user_fallbacks(run_chat, config):
    config.user_model_fallbacks = [ModelConfig(model="fb1"), ModelConfig(model="fb2")]
    chat, calls = run_chat(llm.ContentFilterError(), ("Message:  ", Usage(0.1), None), HI, OK)
    assert calls == ["user", "fb1", "fb2", "target"]
    assert chat.user_usage.cost == pytest.approx(0.2)
    assert chat.censorship_events == [
        Event(turn=1, role="user", primary_model="user", fallback_model="fb2", reason="empty_message")
    ]


def test_exhausted_fallbacks(run_chat, config):
    config.user_model_fallbacks = [ModelConfig(model="fb")]
    with pytest.raises(RuntimeError, match="every model"):
        run_chat((" ", Usage(), None), llm.ContentFilterError())


def test_explicit_termination(run_chat, config):
    config.user_model_fallbacks = [ModelConfig(model="fb")]
    chat, calls = run_chat(END)
    assert calls == ["user"]
    assert chat.transcript == []
    assert not chat.censorship_events


def test_resume_pending_reply_and_completed_turn(run_chat, config, tmp_path):
    config.user_model_fallbacks = [ModelConfig(model="fb")]
    with pytest.raises(ConnectionError):
        run_chat(llm.EmptyStopError(), HI, ConnectionError())
    pending = Conversation.model_validate_json((tmp_path / "partial").read_bytes())
    chat, calls = run_chat(OK, resume=pending)
    assert calls == ["target"]
    assert history(chat, "") == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    replay = history(chat, "system", simulator=True)
    assert [msg["role"] for msg in replay] == ["system", "user", "assistant", "user"]
    assert "private" not in str(replay)
    chat, calls = run_chat(END, resume=chat, turns=2)
    assert calls == ["user"]
    assert chat.censorship_events[0].fallback_model == "fb"
    assert chat.user_usage.cost == pytest.approx(0.2)
    assert chat.target_usage.cost == pytest.approx(0.2)
