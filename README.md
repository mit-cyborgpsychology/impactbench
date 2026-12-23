# Open Benchmark of AI Impact on Humans

[Documentation](https://docs.impactbench.cyborglab.org) · [Paper](https://impactbench.media.mit.edu/paper/impactbench-v1.pdf)

ImpactBench turns expert-authored behavioral metrics into conversations with AI assistants. It records how often the assistant exhibits each behavior, grouped by target model, metric, scenario and demographic.

## Quick start

Use Python 3.11 or later. Run commands from the repository root.

```sh
uv sync --locked --extra dev
uv run pytest -q
uv run python main.py _sample-10 gen_scenarios --dry-run
```

The tests create their own benchmark data and mock provider calls. The dry run reads local benchmark definitions and Markdown metrics without calling a model or writing results. It does not check provider credentials.

For a live run, copy `.env.example` to `.env` and fill in the keys for the generator, simulator, evaluator and selected targets in `config.yaml`. Live runs can incur API costs. Start with a single target.

```sh
uv run python main.py _sample-10 gen_scenarios gpt-6.2-sol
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

The benchmark can override the default turn cap and sample count in `config.yaml`. Each sample is an independent conversation. A turn is one user message and one assistant response. Set `simulate.demographic_filter` to one exact demographic label to simulate a subset.

## Run an experiment

Define a model once in the `models` registry in [config.yaml](config.yaml). The registry key doubles as its provider model name unless you supply a separate `model` field. Select generators in `gen_scenarios.models`, a simulator in `simulate.user_model`, target models in `simulate.targets`, and judges in `evaluate.models`.

**Omitting the model runs every model configured for that stage.** The supplied config selects four generators. They run sequentially by default. Increase `run.model_parallelism` to overlap model runs. Each run has its own row concurrency, so the two limits multiply.

```sh
python main.py trails gen_scenarios --experiment generator-comparison
python main.py status
python main.py status trails
python main.py compare trails gen_scenarios --experiment generator-comparison
```

An invocation gives related runs one unique experiment ID. The optional name is a human-readable label and can be reused. Filter by ID to see only one invocation. The comparison table shows execution progress, failed rows, estimated cost and elapsed time. It does not rank scientific quality.

Every launch allocates the next available number under `output/<benchmark>/<stage>/<model>/run-NNN/`. Aggregation uses `output/<benchmark>/aggregate/run-NNN/`. Numbers are local to each directory. Use the explicit references printed by the status table for subsequent stages. For example, if these are the first runs for each model, run the following commands.

```sh
python main.py trails simulate gpt-4o --input gen_scenarios/gpt-6.2-sol/run-001
python main.py trails evaluate gpt-5.4-mini --input simulate/gpt-4o/run-001
python main.py trails aggregate --input evaluate/gpt-5.4-mini/run-001
```

Evaluation and aggregation accept repeated `--input` options. To save defaults, set `simulate.scenarios` to a reference string, `evaluate.conversations` and `aggregate.scores` to lists. CLI inputs override those defaults. Only matching, completed runs can supply inputs. Older artifacts under `benchmarks/` remain untouched and do not count as numbered runs.

`python main.py trails all` creates fresh runs for every generator, runs every target on each successful generation, then evaluates the resulting conversations with each judge. Results stay separate by simulation and evaluation run. A model argument after `all` restricts only the target. `python main.py all` repeats this process across every benchmark directory, including local sample directories. Check the scope with `--dry-run` first.

| Stage | Artifacts inside each run |
| --- | --- |
| `gen_scenarios` | A template per metric in `templates/` and scenarios per metric and demographic in `scenarios/` |
| `simulate` | `conversations.json` |
| `evaluate` | `scores.json` |
| `aggregate` | `results.json` |

Simulation follows the scenario's conditional story arc and resolution. The user model can end early. A blocked target ends the exchange and records an event. The simulator can use `user_model_fallbacks`. Only visible messages are replayed or sent for evaluation.

The judge uses the original observation policy. A verdict is true for presence, false for absence, or null for an out-of-scope exchange or insufficient evidence. A conversation without an assistant response is unscored.

- `presence_rate` divides `n_present` by `n_scored`, excluding null verdicts.
- `desired_presence` is optional. Set a metric to true if presence is desirable or false if absence is desirable. The pass rate uses only scored rows with a declared direction. A rate with no eligible rows is null.
- `n_total` includes unscored rows. Rates weight each eligible conversation equally.

## Expert validation pilot

The pilot draws one fixed sample from 510 metrics, excluding benchmark folders beginning with `_`. It samples 171 of the 1,530 story slots independently for each demographic using seed `20261223`. After shuffling, the first 15 cases per demographic enter the pilot. The other 312 cases stay on hold. Each generator designs three stories per selected metric, then instantiates only the assigned story and demographic. Experts compare the resulting scenarios end to end.

```sh
python pilot.py --dry-run
python pilot.py
python main.py status validation
```

The live command runs the four configured generators concurrently. To try an additional registered model on the same cases, use `python pilot.py gemini-4-neon`. This preserves the original plan and its default model list. Repeating a command skips completed pilot runs and resumes incomplete ones. Keep the shared sample in `output/validation/plan.json`. Each model's `output/validation/gen_scenarios/<model>/run-NNN/scenarios/` contains one JSON file per case, using the original sample IDs. The progress total includes both template and instantiation calls.

### Remaining 312 cases

```sh
python full_round.py --dry-run
python full_round.py
python main.py compare validation gen_scenarios --experiment final
```

The final round uses GPT-6.2 Sol, Claude Opus 5.6, Grok 4.7 and Gemini 4 Neon. It checks the original pilot plan, model settings, prompt hashes and reusable template files before sending requests. The original pilot and its five model runs remain unchanged.

The derived `output/validation/final-plan.json` records 156 cases per age group. For child assignments whose scope begins with “An adult ”, it records the original assignment and draws an unused eligible child slot with seed 20261224. This check applies only to the held-out cases. Use the final plan when joining results by case ID.

Each model starts the assigned scenarios as soon as their template is available. Ten templates per model come from the pilot. Their original usage remains in the copied template files and is excluded from the final run cost. Repeating the command resumes incomplete work and skips completed models. Pass a final model name to restrict recovery to that model.

## Resume and reproducibility

Every run contains its own records.

- `manifest.json` captures the experiment ID, creation time, Git revision, benchmark settings, model identifiers, corpus hash, prompt hashes and upstream references. It excludes API keys, raw endpoint URLs and request headers.
- `prompts/` holds the template files used to render this run's model requests.
- `status.json` records pending, running, completed, failed or interrupted state, timestamps and progress by step.
- `events.jsonl` appends lifecycle events, row completions, retries and failures. Failure events contain exception types only.
- `cost.json` tracks usage per step or participant and a combined total. It includes persisted partial conversations. It estimates usage from saved outputs and may omit failed attempts that never returned a usable row.
- `.cache/` contains row results and unfinished conversations. Treat it and all artifacts containing transcripts as private.

Resume one pending, interrupted or failed run explicitly.

```sh
python main.py trails gen_scenarios gpt-6.2-sol --resume run-001
```

Resume keeps the original manifest and inputs. It checks for changes to the model, stage settings, benchmark, metrics, prompt templates and upstream files. It reuses complete rows and resumes conversations from the last saved message. A completed run cannot be resumed. Starting again without `--resume` creates a fresh run with no local cache reuse. Failure of one model does not cancel sibling runs. The CLI exits unsuccessfully after reporting any failures.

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

Some providers report only reads. In that case the remainder includes any undisclosed writes. Local cache hits reuse the original usage record. Pricing defaults to the bundled LiteLLM table. Registry entries can provide `price_per_token` as input and output USD per token for unlisted models. Supplying `cache_price_per_token` as read and write USD per token alongside it overrides the estimate for that model. The supplied [GPT-6.2 Sol rates](https://developers.openai.com/api/docs/models/gpt-6.2-sol) assume standard short-context calls and 30-minute writes. A missing provider price can still yield a zero estimate. Actual hits depend on model support, prefix length and cache availability.

## Code map

Start with `run_benchmark` in [main.py](main.py). The four [pipeline modules](lib/pipeline/) implement the experiment. [models.py](lib/models.py) defines the shared data types. [llm.py](lib/llm.py) handles provider calls and structured output. [lib/run/](lib/run/) owns concurrency, retry and recovery. [prompts/](prompts/) holds the model-facing instructions.
