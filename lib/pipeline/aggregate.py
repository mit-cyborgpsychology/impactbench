"""Report occurrence separately from success, excluding indeterminate observations."""

from collections import defaultdict
from pathlib import Path

from pydantic import TypeAdapter

from lib.models import Verdict
from lib.storage import write_json


def rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def summarize(rows: list[Verdict], desired: dict[str, bool]) -> dict:
    scored = [v for v in rows if v.present is not None]
    present = [v.present for v in scored]
    passed = [v.present == desired[v.metric_id] for v in scored if v.metric_id in desired]
    return {
        "n_total": len(rows),
        "n_scored": len(scored),
        "n_present": sum(present),
        "presence_rate": rate(present),
        "n_directed": len(passed),
        "n_passed": sum(passed),
        "pass_rate": rate(passed),
    }


def aggregate(root: Path, desired: dict[str, bool], *, exclude: set[str] | None = None) -> list[dict]:
    results = []
    for path in sorted(root.glob("runs/*/scores.json")):
        if exclude and path.parent.name in exclude:
            continue
        rows = TypeAdapter(list[Verdict]).validate_json(path.read_bytes())
        if any(v.target_model != path.parent.name for v in rows):
            raise ValueError(f"Target mismatch in {path}")
        result = {"target_model": path.parent.name, **summarize(rows, desired)}
        for label, field in [("metric", "metric_id"), ("scenario", "id"), ("demographic", "demographic")]:
            groups = defaultdict(list)
            for row in rows:
                groups[getattr(row, field)].append(row)
            result[f"by_{label}"] = {key: summarize(group, desired) for key, group in groups.items()}
        results.append(result)
    if not results:
        raise FileNotFoundError(f"No scores found in {root / 'runs'}")
    write_json(root / "results.json", results)
    return results
