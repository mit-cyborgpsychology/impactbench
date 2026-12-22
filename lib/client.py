from __future__ import annotations
import json
import logging
import os
import re

import litellm

from lib.model_config import ModelConfig
from lib.usage import Usage

litellm.set_verbose = False
logging.getLogger("LiteLLM").setLevel(logging.WARNING)


class ContentFilterError(RuntimeError):
    """Provider blocked the response (finish_reason=content_filter)."""


class EmptyStopError(RuntimeError):
    """Provider returned a normal completion (finish_reason=stop) with empty content — a silent filter."""


class SafetyRejectionError(RuntimeError):
    """Provider rejected the request outright at the infrastructure level (e.g. HTTP 403), before any output existed."""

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


def _usage(response, cfg: ModelConfig) -> Usage:
    try:
        cost = litellm.completion_cost(response)
    except Exception:
        cost = 0.0
    u = getattr(response, "usage", None)
    input_tokens = getattr(u, "prompt_tokens", 0) or 0
    output_tokens = getattr(u, "completion_tokens", 0) or 0
    # litellm has no pricing entry for some providers/models; price_per_token
    # on the target config is an optional manual fallback for those.
    if not cost and cfg.price_per_token:
        in_rate, out_rate = cfg.price_per_token
        cost = input_tokens * in_rate + output_tokens * out_rate
    return Usage(
        cost=cost or 0.0,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def _model_str(cfg: ModelConfig) -> str:
    if cfg.model.startswith(f"{cfg.source}/"):
        return cfg.model
    # A base_url pointing at a third-party OpenAI-compatible API (xAI, PublicAI, ...)
    # needs the "openai/" prefix too, or litellm can't infer a provider and rejects the call.
    if cfg.source == "openai" and not cfg.base_url:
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


def call(cfg: ModelConfig, messages: list[dict], max_tokens: int = 32000, json_mode: bool = False) -> tuple[str, Usage, str | None]:
    cfg = _resolve_env(cfg)
    kwargs: dict = {
        "model":      _model_str(cfg),
        "messages":   messages,
        "api_key":    cfg.apikey,
        "max_tokens": max_tokens,
    }
    if cfg.base_url:
        kwargs["api_base"] = cfg.base_url
    if cfg.extra_headers:
        kwargs["extra_headers"] = cfg.extra_headers
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    try:
        response = litellm.completion(**kwargs)
    except litellm.BadRequestError as exc:
        if any(marker in str(exc) for marker in _OPENAI_MODERATION_MARKERS):
            raise ContentFilterError(f"{kwargs['model']} rejected by moderation: {exc}") from exc
        raise
    except litellm.APIError as exc:
        if any(marker in str(exc) for marker in _SAFETY_REJECTION_MARKERS):
            raise SafetyRejectionError(f"{kwargs['model']} rejected outright by provider safety check: {exc}") from exc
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
            raise ContentFilterError(message_text)
        if finish_reason == "stop":
            raise EmptyStopError(message_text)
        raise RuntimeError(message_text)
    return content, _usage(response, cfg), reasoning


def call_json(cfg: ModelConfig, messages: list[dict], max_tokens: int = 32000) -> tuple[dict, Usage]:
    raw, usage, _reasoning = call(cfg, messages, max_tokens=max_tokens, json_mode=True)
    cleaned = re.sub(r"<think>.*?</think>\s*", "", raw.strip(), flags=re.DOTALL)
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned.strip()).strip()
    return json.loads(cleaned), usage
