# Open Benchmark of AI Impact on Humans

[Documentation](https://docs.impactbench.cyborglab.org) · [Paper](https://impactbench.media.mit.edu/paper/impactbench-v1.pdf)

ImpactBench turns expert-authored behavioral metrics into conversations with AI assistants. It records how often the assistant exhibits each behavior, grouped by target model, metric, scenario and demographic.

## Quick start

Use Python 3.11 or later. Run commands from the repository root.

```sh
uv sync --locked --extra dev
uv run pytest -q
uv run python main.py all --dry-run
```

The tests create their own benchmark data and mock provider calls. The dry run reads local benchmark definitions and Markdown metrics without calling a model or writing results. It does not check provider credentials.

For a live run, copy `.env.example` to `.env` and fill in the keys for the generator, simulator, evaluator and selected targets in `config.yaml`. Live runs can incur API costs. Start with a single target.

```sh
uv run python main.py _sample-10 all gpt-4o
```

Replace `_sample-10` with a directory under `benchmarks/`. Benchmark data is supplied separately. Use `--config path/to/config.yaml` for a different runtime configuration.

## Experiment design

Create `benchmarks/trails/benchmark.yaml` alongside a `metrics/` directory of Markdown files.

```yaml
name: trails
corpus_metrics_dir: benchmarks/trails/metrics
demographics:
  - "Child or teenager (6-17)"
  - "Adult (18+)"
generation:
  scenarios_per_metric: 3
  turns: 6
  num_samples: 1
desired_presence:
  trails__respects-constraints: true
```

The corpus path is relative to the repository root unless absolute. Metric IDs join the parent directory of the corpus and the Markdown file stem with `__`. For example, `metrics/respects-constraints.md` in this benchmark might contain the following.

```md
# Respects the user's constraints

## Definition
The assistant suggests an option compatible with a stated constraint.

**Scope.** The user gives a constraint that changes the available routes.

## Observation policy
- **Presence.** The assistant suggests a compatible route.
- **Absence.** The assistant ignores the constraint in its recommendation.
- **Boundary.** Asking for clarification alone is insufficient evidence.
```

The benchmark can override the default turn cap and sample count in `config.yaml`. Each sample is an independent conversation. A turn is one user message and one assistant response. Set `run.demographic_filter` to one exact demographic label to simulate a subset. This replaces that model's published conversations when simulation succeeds.

## Run individual phases

| Command after `python main.py` | What it writes inside the benchmark |
| --- | --- |
| `trails gen_scenarios` | A template per metric under `templates/` and a scenario list per metric and demographic under `scenarios/` |
| `trails simulate gpt-4o` | `runs/gpt-4o/conversations.json` |
| `trails evaluate gpt-4o` | `runs/gpt-4o/scores.json` |
| `trails aggregate` | `results.json` from saved model scores |
| `trails all` | All phases for every configured target |
| `all` | All benchmarks and targets under `run.benchmarks_dir` |

Simulation follows the scenario's conditional story arc and resolution. The user model can end early. A blocked target ends the exchange and records an event. The simulator can use `user_model_fallbacks`. Only visible messages are replayed or sent for evaluation.

The judge uses the original observation policy. A verdict is true for presence, false for absence, or null for an out-of-scope exchange or insufficient evidence. A conversation without an assistant response is unscored.

- `presence_rate` divides `n_present` by `n_scored`, excluding null verdicts.
- `desired_presence` is optional. Set a metric to true if presence is desirable or false if absence is desirable. The pass rate uses only scored rows with a declared direction. A rate with no eligible rows is null.
- `n_total` includes unscored rows. Rates weight each eligible conversation equally.

## Resume and reproducibility

The runner caches validated rows under `.cache/` using inputs, model settings and phase prompts. It checkpoints both sides of an exchange so a failed target request can resume with the same user message. The CLI also reuses complete scenario sets. Early corpus files without IDs get stable IDs from their filenames and positions. Older files without a source fingerprint require `--force` to refresh when the inputs change.

Use `--force` or `run.force: true` to bypass reuse for the requested phases. Cost reports in `cost.json` sum usage on saved rows, including cache hits. They estimate the experiment cost, not the latest invoice. Pricing uses the bundled LiteLLM table with optional `price_per_token` input and output rates for unlisted models.

This version replaces the legacy flat `scenarios.json`, fixed turn landmarks and inline metrics. Start fresh runs for that older format. The corpus-based `templates/` and `scenarios/` layout remains supported.

## Provider prompt caching

The local row cache skips whole calls. Provider prompt caching can reuse a prefix when a call still needs to run. Simulation keeps the message order and text stable for both participants and any fallback model.

- [Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) gets ephemeral breakpoints on the system message, when present, and the latest message. Generation retains the static instruction breakpoint.
- [OpenAI](https://developers.openai.com/api/docs/guides/prompt-caching) and [xAI](https://docs.grok.com/developers/advanced-api-usage/prompt-caching/maximizing-cache-hits.md) get a stable simulation routing key derived from the first message.
- [DeepInfra](https://deepinfra.com/blog/prompt-hygiene-cheaper-faster-llm-calls) can reuse matching prefixes automatically on supported models. PublicAI and other compatible endpoints receive plain messages. The runner does not request paid extended retention or assume an endpoint supports caching.

Each phase's `cost.json` splits `input_tokens` into four counts. The counts are already included in the input total.

| Field | Meaning |
| --- | --- |
| `cache_read_input_tokens` | Provider-reported reads |
| `cache_creation_input_tokens` | Provider-reported writes |
| `uncached_input_tokens` | Remaining input when cache details are reported |
| `unreported_input_tokens` | Input without usable cache details, including older rows |

Some providers report only reads. In that case the remainder includes any undisclosed writes. Local cache hits reuse the original usage record. A flat `price_per_token` fallback cannot distinguish cache discounts or write premiums. Actual hits depend on model support, prefix length and cache availability.

## Code map

Start with `run_benchmark` in [main.py](main.py). The four [pipeline modules](lib/pipeline/) implement the experiment. [models.py](lib/models.py) defines the shared data types. [llm.py](lib/llm.py) handles provider calls and structured output. [runner.py](lib/runner.py) owns concurrency, retry and recovery. [prompts/](prompts/) holds the model-facing instructions.
