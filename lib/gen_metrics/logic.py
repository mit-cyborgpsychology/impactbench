from __future__ import annotations

from lib.client import call_json
from lib.metric import Metric
from lib.model_config import ModelConfig
from lib.prompts import load
from lib.usage import Usage


def generate_metrics(name: str, description: str, user_cfg: ModelConfig) -> tuple[list[Metric], Usage]:
    prompt = [
        {"role": "system", "content": load("benchmark_designer_system.txt")},
        {"role": "user", "content": load("generate_metrics.txt",
            benchmark_name=name,
            description=description,
        )},
    ]
    result, usage = call_json(user_cfg, prompt)
    # Parsing each entry here, right after the LLM call, means a malformed
    # metric fails with a clear pydantic error instead of a cryptic KeyError
    # three phases later.
    metrics = [
        Metric.model_validate(m).model_copy(update={"id": f"m{i:02d}"})
        for i, m in enumerate(result.get("metrics", []), 1)
    ]
    return metrics, usage
