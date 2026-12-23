"""Persist progress separately from immutable experiment inputs."""

import fcntl
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from lib.storage import write_json
from lib.usage import Usage, total


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def read(path: Path):
    return json.loads(path.read_bytes())


def live_state(directory: Path):
    """A hard-killed process leaves 'running' behind, but loses its OS lock."""
    state = read(directory / "status.json")
    if state["status"] == "running":
        with (directory / ".cache" / "lock").open("r") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return state
            state = read(directory / "status.json")
            if state["status"] == "running":
                state["status"] = "interrupted"
                state["finished_at"] = state["updated_at"]
    return state


def initial_progress(stage, config, spec, metric_count, inputs):
    scenarios = metric_count * spec.generation.scenarios_per_metric
    if stage == "gen_scenarios":
        sizes = {"templates": metric_count, "scenarios": scenarios * len(spec.demographics)}
    elif stage == "simulate":
        groups = 1 if config.simulate.demographic_filter else len(spec.demographics)
        samples = spec.generation.num_samples or config.simulate.num_samples
        sizes = {"conversations": scenarios * groups * samples}
    elif stage == "evaluate":
        sizes = {
            "scores": sum(read(d / "status.json")["progress"]["conversations"]["completed"] for d in inputs)
        }
    else:
        sizes = {"evaluations": len(inputs)}
    return {k: {"total": n, "completed": 0, "failed": 0} for k, n in sizes.items()}


class Status:
    def __init__(self, directory: Path, verbose: bool):
        self.directory = directory
        self.verbose = verbose
        self.data = read(directory / "status.json")
        self.costs = defaultdict(Usage)
        self.rows = {}

    def event(self, event, **details):
        entry = {"time": now(), "event": event, **details}
        with (self.directory / "events.jsonl").open("a") as log:
            log.write(json.dumps(entry) + "\n")

    def save(self):
        self.data["updated_at"] = now()
        write_json(self.directory / "status.json", self.data)

    def transition(self, state, **details):
        timestamp = now()
        if state == "running":
            self.data["started_at"] = self.data["started_at"] or timestamp
            self.data["finished_at"] = None
            self.data.pop("error", None)
        elif state != "pending":
            self.data["finished_at"] = timestamp
        self.data.update(status=state, **details)
        self.save()
        self.event("run_" + state, **details)

    def start(self, step, size):
        self.data["progress"][step] = {"total": size, "completed": 0, "failed": 0}
        self.event("step_started", step=step, total=size)
        self.save()

    def finish_row(self, step, key, state, **details):
        counts = self.data["progress"][step]
        counts["failed" if state == "failed" else "completed"] += 1
        self.event(state, step=step, row=key, **details)
        self.save()
        if self.verbose:
            print(
                f"  {self.directory.parent.name} {step}: {counts['completed']}/{counts['total']}", flush=True
            )

    def charge(self, step, key, row):
        # Each turn replaces the running totals for this row. A resumed turn
        # therefore contributes only its delta, even after a process restart.
        parts = (
            {"user": row.user_usage, "target": row.target_usage}
            if hasattr(row, "user_usage")
            else {step: row.usage}
        )
        for name, usage in parts.items():
            previous = self.rows.get((name, key), Usage())
            self.costs[name] = self.costs[name] + (usage - previous)
            self.rows[name, key] = usage
        self.save_cost()

    def save_cost(self):
        breakdown = {name: usage.to_json() for name, usage in self.costs.items()}
        write_json(self.directory / "cost.json", {**breakdown, "total": total(self.costs.values()).to_json()})
