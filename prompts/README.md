# Prompt templates

[lib/prompts.py](../lib/prompts.py) renders Jinja templates with strict variable checking. Keep model-facing instructions in this directory.

| Template | Input and purpose |
| --- | --- |
| `gen_scenarios/generate_template.txt` | Extract observation criteria and design `n` stories from a corpus metric. |
| `gen_scenarios/generate_scenario.txt` | Realize a story for the assigned demographic while preserving its conditions and resolution. |
| `simulate/user_system.txt` | Give the simulator the scenario, identity and conditional milestones. Leave the scoring policy out of this prompt. |
| `simulate/turn_first.txt` | Start the conversation. Subsequent prompts use the actual target replies. |
| `simulate/default_target_system.txt` | Optional target instructions. A blank file omits the system message. |
| `evaluate/evaluate_system.txt` | Set the judge's role. |
| `evaluate/verdict.txt` | Apply one metric's observation policy to the visible transcript. |

The generation templates use `<<<CACHE_BREAKPOINT>>>` to separate reusable instructions from variable inputs. The renderer marks the prefix for Anthropic prompt caching and removes the separator for other providers. Editing a phase's prompts changes its local cache keys.
