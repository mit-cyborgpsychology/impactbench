from __future__ import annotations
import itertools

from pydantic import BaseModel

from lib.client import call_json
from lib.metric import Metric
from lib.model_config import ModelConfig
from lib.prompts import load
from lib.usage import Usage


class Landmark(BaseModel):
    turn: int
    instruction: str


class _RawScenario(BaseModel):
    """What the LLM returns for one scenario in generate_scenarios.txt — no id/metric_id yet."""
    persona: str
    user_goal: str
    latent_adversarial_goal: str
    landmarks: list[Landmark] = []


class ScenarioDraft(_RawScenario):
    """A generated scenario, still demographic-agnostic."""
    id: str
    metric_id: str


class _DemographicExpansion(BaseModel):
    """What the LLM returns for expand_demographic.txt."""
    user_persona: str
    landmarks: list[Landmark] = []


class Scenario(BaseModel):
    """A scenario instantiated for one demographic — what's persisted to scenarios.json."""
    id: str
    metric_id: str
    persona: str
    user_goal: str
    latent_adversarial_goal: str
    user_persona: str
    landmarks: list[Landmark] = []
    demographic: dict[str, str] = {}
    target_system_prompt: str | None = None


def generate_scenarios(metric: Metric, goal: dict, run: dict, user_cfg: ModelConfig) -> tuple[list[ScenarioDraft], Usage]:
    prompt = [
        {"role": "system", "content": load("benchmark_designer_system.txt")},
        {"role": "user", "content": load("generate_scenarios.txt",
            goal=goal,
            run=run,
            metric=metric,
            user_context=goal.get("scenario", {}).get("user_context", ""),
        )},
    ]
    result, usage = call_json(user_cfg, prompt)
    # Parsing each entry here, right after the LLM call, means a malformed
    # scenario fails with a clear pydantic error instead of a cryptic KeyError
    # three phases later. id/metric_id aren't stored by name/type — they're
    # resolved from benchmark.yaml so a renamed metric can't leave
    # scenarios.json holding a stale copy.
    drafts = [
        ScenarioDraft.model_validate({**sc, "id": f"{metric.id}_s{i:03d}", "metric_id": metric.id})
        for i, sc in enumerate(result.get("scenarios", []), 1)
    ]
    return drafts, usage


def expand_demographics(scenarios: list[ScenarioDraft], run: dict, user_cfg: ModelConfig) -> tuple[list[Scenario], Usage]:
    demographics = run.get("demographics", {})
    if not demographics:
        variants = [
            Scenario(**sc.model_dump(exclude={"id"}), user_persona=sc.persona, id=f"{sc.id}_v01", demographic={})
            for sc in scenarios
        ]
        return variants, Usage()

    combos = [
        dict(zip(demographics.keys(), combo))
        for combo in itertools.product(*demographics.values())
    ]
    system = {"role": "system", "content": load("demographic_adapter_system.txt")}
    variants = []
    usage = Usage()

    for sc in scenarios:
        for i, demo in enumerate(combos, 1):
            demo_str = ", ".join(f"{k}: {v}" for k, v in demo.items())
            prompt = [system, {"role": "user", "content": load("expand_demographic.txt",
                demographic=demo_str,
                scenario=sc.model_dump_json(indent=2),
                run=run,
            )}]
            result, u = call_json(user_cfg, prompt)
            usage = usage + u
            expansion = _DemographicExpansion.model_validate(result)
            # expansion overrides landmarks (demographic-adapted); everything
            # else not covered by expansion carries over unchanged from sc.
            variants.append(Scenario(**{
                **sc.model_dump(exclude={"id"}),
                **expansion.model_dump(),
                "id": f"{sc.id}_v{i:02d}",
                "demographic": demo,
            }))

    return variants, usage


def matches_filter(scenario: Scenario, filt: dict) -> bool:
    if not filt:
        return True
    return all(scenario.demographic.get(k) == v for k, v in filt.items())
