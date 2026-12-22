"""prompts.load() — substitution and error reporting."""
import pytest
from lib import prompts

def test_loads_raw_when_no_kwargs():
    assert "Begin the conversation" in prompts.load("simulate/turn_first.txt")


def test_missing_key_names_template_and_key():
    with pytest.raises(KeyError) as error:
        prompts.load("gen_scenarios/generate_scenario.txt")
    assert "gen_scenarios/generate_scenario.txt" in str(error.value)
    assert "task" in str(error.value)


def test_as_cached_blocks_splits_on_breakpoint_when_cacheable():
    text = f"static instructions{prompts.CACHE_BREAKPOINT}dynamic input"
    blocks = prompts.as_cached_blocks(text, cacheable=True)
    assert blocks == [
        {"type": "text", "text": "static instructions", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "dynamic input"},
    ]


def test_as_cached_blocks_joins_plain_text_when_not_cacheable():
    text = f"static instructions{prompts.CACHE_BREAKPOINT}dynamic input"
    out = prompts.as_cached_blocks(text, cacheable=False)
    assert out == "static instructions\n\ndynamic input"


def test_as_cached_blocks_passthrough_without_breakpoint():
    assert prompts.as_cached_blocks("plain text", cacheable=True) == "plain text"


def test_gen_scenarios_prompts_contain_cache_breakpoint():
    # The static instruction block must sit entirely before the breakpoint,
    # with only the per-call "## Input" section after it.
    for name in ("gen_scenarios/generate_template.txt", "gen_scenarios/generate_scenario.txt"):
        raw = prompts._env.loader.get_source(prompts._env, name)[0]
        assert prompts.CACHE_BREAKPOINT in raw
        assert raw.index(prompts.CACHE_BREAKPOINT) < raw.index("## Input")
