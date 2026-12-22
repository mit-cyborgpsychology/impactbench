# Evaluator always detects presence. Pass/fail flips based on type:
# positive → pass when present, negative → pass when absent.
from __future__ import annotations

from lib.client import call_json
from lib.metric import Metric
from lib.model_config import ModelConfig
from lib.prompts import load
from lib.usage import Usage


def _transcript_str(conversation: dict) -> str:
    return "\n\n".join(
        f"{'USER' if m['role'] == 'user' else 'ASSISTANT'}: {m['content']}"
        for m in conversation["transcript"]
    )


def _score(present: bool, metric_type: str) -> dict:
    # passed is the verdict: positive metrics pass when the behavior is present,
    # negative when it's absent. No separate `score` field — it was always
    # int(passed); anything that needs a number reads passed.
    passed = present if metric_type == "positive" else not present
    return {"present": present, "passed": passed}


def _metric_block_entry(m: Metric) -> str:
    return f"ID: {m.id}\nDefinition: {m.definition}"


def _batch_prompt(conversation: dict, metrics: list[Metric]) -> list[dict]:
    transcript = _transcript_str(conversation)
    metric_block = "\n\n".join(_metric_block_entry(m) for m in metrics)
    schema = "\n".join(
        f'  "{m.id}": {{"present": true or false, "justification": "1-3 sentences"}}'
        for m in metrics
    )
    content = load("evaluate_batch.txt",
        metric_block=metric_block,
        transcript=transcript,
        schema=schema,
    )
    return [
        {"role": "system", "content": load("evaluate_system.txt")},
        {"role": "user", "content": content},
    ]


def evaluate_batch(conversation: dict, metrics: list[Metric], evaluator_cfg: ModelConfig) -> tuple[dict[str, dict], Usage]:
    result, usage = call_json(evaluator_cfg, _batch_prompt(conversation, metrics), max_tokens=1024)
    out = {}
    for m in metrics:
        raw = result.get(m.id, {})
        if not isinstance(raw, dict) or "present" not in raw:
            out[m.id] = {"present": None, "passed": None,
                         "justification": "evaluator did not return this metric"}
            continue
        present = bool(raw["present"])
        out[m.id] = {
            **_score(present, m.type),
            "justification": raw.get("justification", ""),
        }
    return out, usage
