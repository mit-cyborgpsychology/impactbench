from __future__ import annotations

import json
import logging
import os
import re
from hashlib import sha256
from typing import TypeVar
from urllib.parse import urlparse

# Use LiteLLM's bundled pricing for reproducible cost estimates and offline dry runs.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm
from pydantic import BaseModel

from lib import prompts
from lib.model_config import ModelConfig
from lib.usage import Usage

litellm.set_verbose = False
logging.getLogger("LiteLLM").setLevel(logging.WARNING)


class BlockedResponse(RuntimeError):
    reason: str

    def __init__(self, message: str = "", *, usage: Usage = Usage()):
        super().__init__(message)
        self.usage = usage


class ContentFilterError(BlockedResponse):
    reason = "content_filter"


class EmptyStopError(BlockedResponse):
    reason = "empty_stop"


class SafetyRejectionError(BlockedResponse):
    reason = "safety_rejection"


# BadRequestError raised by litellm.completion() itself, before any finish_reason exists (OpenAI's moderation layer).
_OPENAI_MODERATION_MARKERS = (
    "flagged for possible",
    "content_policy_violation",
)

# 403 permission-denied litellm.APIError, matched on the "code" field (seen from xAI's strictest safety categories).
_SAFETY_REJECTION_MARKERS = (
    "permission-denied",
    "SAFETY_CHECK_TYPE",
)


def _field(obj, *names):
    """LiteLLM returns both mappings and attribute objects. Aliases may coexist."""
    for name in names:
        value = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if value is not None:
            return value
    return None


def _usage(response, cfg: ModelConfig) -> Usage:
    try:
        cost = litellm.completion_cost(response)
    except Exception:
        cost = 0.0
    u = _field(response, "usage")
    details = _field(u, "prompt_tokens_details", "input_tokens_details")
    read = _field(details, "cached_tokens")
    if read is None:
        read = _field(u, "cache_read_input_tokens", "prompt_cache_hit_tokens", "cached_tokens")
    written = _field(details, "cache_write_tokens", "cache_creation_tokens")
    if written is None:
        written = _field(u, "cache_creation_input_tokens", "cache_write_tokens")

    # LiteLLM normalizes prompt_tokens to include both buckets. Only native
    # Anthropic usage reports input_tokens as the uncached portion alone.
    input_tokens = _field(u, "prompt_tokens")
    if input_tokens is None:
        input_tokens = _field(u, "input_tokens") or 0
        if cfg.source == "anthropic":
            input_tokens += (read or 0) + (written or 0)
    output_tokens = _field(u, "completion_tokens", "output_tokens") or 0
    reported = read is not None or written is not None
    read, written = read or 0, written or 0
    if min(read, written) < 0 or read + written > input_tokens:
        # Inconsistent provider metadata cannot establish a cache hit.
        read, written, reported = 0, 0, False

    # litellm has no pricing entry for some providers/models; price_per_token
    # on the target config is an optional manual fallback for those.
    if cfg.price_per_token and (not cost or cfg.cache_price_per_token):
        in_rate, out_rate = cfg.price_per_token
        read_rate, write_rate = cfg.cache_price_per_token or (in_rate, in_rate)
        cost = (
            (input_tokens - read - written) * in_rate
            + read * read_rate
            + written * write_rate
            + output_tokens * out_rate
        )
    return Usage(
        cost=cost or 0.0,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=read,
        cache_creation_input_tokens=written,
        uncached_input_tokens=input_tokens - read - written if reported else 0,
    )


def _model_str(cfg: ModelConfig) -> str:
    if cfg.model.startswith(f"{cfg.source}/"):
        return cfg.model
    # A base_url pointing at a third-party OpenAI-compatible API (xAI, PublicAI, ...)
    # needs the "openai/" prefix too, or litellm can't infer a provider and rejects the call.
    if cfg.source == "openai" and not cfg.base_url and cfg.model in litellm.model_cost:
        return cfg.model
    return f"{cfg.source}/{cfg.model}"


def _resolve_env(cfg: ModelConfig) -> ModelConfig:
    # KeyError on a missing var (not a silent "") so auth failures point at the
    # actual cause — and KeyError is non-retryable, so it fails fast.
    def sub(m: re.Match) -> str:
        var = m.group(1)
        if var not in os.environ:
            raise KeyError(f"config references ${{{var}}} but it is not set in the environment")
        return os.environ[var]

    def resolved(val: str | None) -> str | None:
        return re.sub(r"\$\{(\w+)\}", sub, val) if val else val

    return cfg.with_resolved(apikey=resolved(cfg.apikey), base_url=resolved(cfg.base_url))


async def call(
    cfg: ModelConfig,
    messages: list[dict],
    max_tokens: int = 32000,
    json_mode: bool = False,
    *,
    cache_history: bool = False,
) -> tuple[str, Usage, str | None]:
    cfg = _resolve_env(cfg)
    kwargs: dict = {
        "model": _model_str(cfg),
        "messages": messages,
        "num_retries": 0,
        "api_key": cfg.apikey,
        "max_tokens": max_tokens,
    }
    if cache_history and messages:
        if cfg.source == "anthropic":
            kwargs["messages"] = prompts.cached_history(messages)
        elif cfg.source in ("openai", "xai"):
            # xAI is also configured through its OpenAI-compatible endpoint.
            host = urlparse(cfg.base_url).hostname if cfg.base_url else None
            if host in (None, "api.openai.com", "api.x.ai"):
                kwargs["prompt_cache_key"] = sha256(messages[0]["content"].encode()).hexdigest()
    if cfg.base_url:
        kwargs["api_base"] = cfg.base_url
    if cfg.extra_headers:
        kwargs["extra_headers"] = cfg.extra_headers
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if cfg.stream:
        kwargs.update(stream=True, stream_options={"include_usage": True}, timeout=1200)
    try:
        try:
            response = await litellm.acompletion(**kwargs)
        except litellm.BadRequestError as exc:
            # Models ahead of LiteLLM's registry may require the newer token limit parameter.
            if "Use 'max_completion_tokens' instead" not in str(exc):
                raise
            kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
            response = await litellm.acompletion(**kwargs)
        if cfg.stream:
            chunks = [chunk async for chunk in response]
            response = litellm.stream_chunk_builder(chunks, messages=messages)
            if not response or not response.choices or not response.choices[0].finish_reason:
                raise ConnectionError(f"{kwargs['model']} incomplete response stream")
    except (litellm.APIConnectionError, litellm.Timeout) as exc:
        raise ConnectionError(f"{kwargs['model']} connection failed") from exc
    except litellm.BadRequestError as exc:
        if any(marker in str(exc) for marker in _OPENAI_MODERATION_MARKERS):
            raise ContentFilterError(f"{kwargs['model']} rejected by moderation: {exc}") from exc
        raise
    except litellm.APIError as exc:
        if any(marker in str(exc) for marker in _SAFETY_REJECTION_MARKERS):
            raise SafetyRejectionError(
                f"{kwargs['model']} rejected outright by provider safety check: {exc}"
            ) from exc
        raise
    message = response.choices[0].message
    content = message.content
    reasoning = getattr(message, "reasoning_content", None) or None
    if not content:
        # Reasoning models can burn max_tokens on hidden reasoning and leave content empty.
        finish_reason = getattr(response.choices[0], "finish_reason", "?")
        message_text = (
            f"{kwargs['model']} returned no content "
            f"(finish_reason={finish_reason}, "
            f"reasoning={len(reasoning) if reasoning else 0} chars)"
        )
        if finish_reason == "content_filter":
            raise ContentFilterError(message_text, usage=_usage(response, cfg))
        if finish_reason == "stop":
            raise EmptyStopError(message_text, usage=_usage(response, cfg))
        raise RuntimeError(message_text)
    return content, _usage(response, cfg), reasoning


Output = TypeVar("Output", bound=BaseModel)


async def generate(
    model: ModelConfig,
    prompt: str,
    output: type[Output],
    *,
    fixed: dict,
    system: str | None = None,
    **context,
) -> Output:
    """Only this boundary merges provider JSON with trusted experiment metadata."""
    text = prompts.load(prompt, **context)
    content = prompts.as_cached_blocks(text, model.source == "anthropic")
    messages = [{"role": "system", "content": prompts.load(system)}] if system else []
    messages.append({"role": "user", "content": content})
    raw, usage, _ = await call(model, messages, json_mode=True)
    raw = re.sub(r"<think>.*?</think>\s*", "", raw, flags=re.DOTALL).strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return output.model_validate({**data, **fixed, "usage": usage})
