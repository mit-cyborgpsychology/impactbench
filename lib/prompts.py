from contextlib import contextmanager
from contextvars import ContextVar

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from jinja2.exceptions import UndefinedError

from lib.paths import PROMPTS

_env = Environment(
    loader=FileSystemLoader(PROMPTS),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
)


_current = ContextVar("prompt_environment", default=_env)


@contextmanager
def snapshot(directory):
    """Render the immutable copy belonging to this task, including parallel model runs."""
    token = _current.set(_env.overlay(loader=FileSystemLoader(directory)))
    try:
        yield
    finally:
        _current.reset(token)


def load(name: str, **context) -> str:
    try:
        return _current.get().get_template(name).render(**context)
    except UndefinedError as e:
        raise KeyError(f"prompt template {name!r}: {e} (given: {sorted(context)})") from e


CACHE_BREAKPOINT = "<<<CACHE_BREAKPOINT>>>"


def as_cached_blocks(text: str, cacheable: bool) -> str | list[dict]:
    """Splits text on CACHE_BREAKPOINT into Anthropic content blocks, marking
    everything before the breakpoint as an ephemeral cache prefix. Only
    Anthropic honors cache_control, so callers should pass cacheable=False
    (plain string, unchanged behavior) for other providers."""
    if CACHE_BREAKPOINT not in text:
        return text
    static, _, dynamic = text.partition(CACHE_BREAKPOINT)
    static, dynamic = static.rstrip("\n"), dynamic.lstrip("\n")
    if not cacheable:
        return f"{static}\n\n{dynamic}"
    return [
        {"type": "text", "text": static, "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": dynamic},
    ]


def cached_history(messages: list[dict]) -> list[dict]:
    """Mark the system prefix and the growing conversation on this request only."""
    result = list(messages)
    for i, message in enumerate(messages):
        if message["role"] == "system" or i == len(messages) - 1:
            block = {"type": "text", "text": message["content"], "cache_control": {"type": "ephemeral"}}
            result[i] = {**message, "content": [block]}
    return result
