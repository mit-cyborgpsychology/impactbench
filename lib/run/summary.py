"""Read-only inspection of experiments, including runs still in progress."""

from datetime import datetime, timezone
from pathlib import Path

from lib.run.status import live_state, read


def display(paths, experiment=None):
    rows = []
    for path in paths:
        try:
            info = read(path / "manifest.json")
            if experiment and experiment not in (info["experiment_id"], info.get("experiment_name")):
                continue
            state = live_state(path)
            cost = read(path / "cost.json")["total"]
        except FileNotFoundError:
            continue  # A concurrent launch may still be allocating its directory.
        progress = state["progress"].values()
        done = sum(p["completed"] for p in progress)
        count = sum(p["total"] for p in progress)
        failed = sum(p["failed"] for p in progress)
        duration = "-"
        if state["started_at"]:
            end = (
                datetime.fromisoformat(state["finished_at"])
                if state["finished_at"]
                else datetime.now(timezone.utc)
            )
            duration = f"{(end - datetime.fromisoformat(state['started_at'])).total_seconds():.1f}s"
        rows.append(
            [
                info["benchmark"],
                info["stage"],
                info["model"] or "-",
                info["run"],
                info["experiment_id"],
                info.get("experiment_name") or "-",
                state["status"],
                f"{done}/{count}",
                str(failed),
                f"${cost['cost']:.6f}",
                duration,
            ]
        )
    if not rows:
        print("No matching runs.")
        return
    rows.insert(0, "BENCHMARK STAGE MODEL RUN EXPERIMENT NAME STATUS PROGRESS FAILED COST TIME".split())
    widths = [max(map(len, col)) for col in zip(*rows)]
    for row in rows:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())


def discover(root: Path, benchmark=None, stage=None):
    paths = [*root.glob("*/*/*/run-*/manifest.json"), *root.glob("*/aggregate/run-*/manifest.json")]
    for path in sorted(paths):
        relative = path.relative_to(root)
        if benchmark and relative.parts[0] != benchmark:
            continue
        if stage and relative.parts[1] != stage:
            continue
        yield path.parent
