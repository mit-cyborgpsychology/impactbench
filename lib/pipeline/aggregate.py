"""Report occurrence separately from success, excluding indeterminate observations."""

from collections import defaultdict

from pydantic import TypeAdapter

from lib.models import Verdict
from lib.run import Run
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


async def aggregate(run: Run) -> list[dict]:
    desired = run.spec.desired_presence
    results = []
    run.status.start("evaluations", len(run.inputs))
    for ref, path in zip(run.manifest["inputs"], run.inputs, strict=True):
        verdicts = TypeAdapter(list[Verdict]).validate_json((path / "scores.json").read_bytes())
        sources = defaultdict(list)
        for verdict in verdicts:
            sources[verdict.simulation_run, verdict.target_model].append(verdict)
        for (source, target), rows in sources.items():
            result = {
                "evaluation_run": ref,
                "simulation_run": source,
                "target_model": target,
                **summarize(rows, desired),
            }
            for label, field in [("metric", "metric_id"), ("scenario", "id"), ("demographic", "demographic")]:
                groups = defaultdict(list)
                for row in rows:
                    groups[getattr(row, field)].append(row)
                result[f"by_{label}"] = {key: summarize(group, desired) for key, group in groups.items()}
            results.append(result)
        run.status.finish_row("evaluations", ref, "completed")
    if not results:
        raise ValueError("No scores to aggregate")
    write_json(run.path / "results.json", results)
    return results
