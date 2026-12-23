"""Allocate numbered directories and bind a run to its exact inputs."""

import asyncio
import fcntl
import re
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from pathlib import Path

from lib import prompts
from lib.config import Benchmark, Config, Target
from lib.corpus_metric import CorpusMetric
from lib.paths import PROMPTS, ROOT
from lib.run.runner import fingerprint, map_rows
from lib.run.status import Status, initial_progress, now, read
from lib.storage import write_json

UPSTREAM = {"simulate": "gen_scenarios", "evaluate": "simulate", "aggregate": "evaluate"}


@cache
def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def allocate(parent: Path) -> Path:
    highest = max((int(p.name[4:]) for p in parent.glob("run-*") if p.name[4:].isdigit()), default=0)
    while True:
        highest += 1
        directory = parent / f"run-{highest:03d}"
        try:
            directory.mkdir(parents=True)
            return directory
        except FileExistsError:  # Concurrent launch from another process.
            continue


def checked_input(root: Path, stage: str, ref: str, corpus_hash: str) -> Path:
    required = UPSTREAM[stage]
    if not re.fullmatch(rf"{required}/[A-Za-z0-9_][\w.-]*/run-\d{{3,}}", ref):
        raise ValueError(f"Expected {required}/<model>/run-NNN, got {ref!r}")
    path = root / ref
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Input outside benchmark: {ref}")
    manifest = read(path / "manifest.json")
    if manifest["run"] != path.name or manifest["model"] != path.parent.name:
        raise ValueError(f"Input manifest does not match path: {ref}")
    if (
        manifest["stage"] != required
        or manifest["benchmark"] != root.name
        or manifest["corpus_hash"] != corpus_hash
    ):
        raise ValueError(f"Input does not match benchmark or corpus: {ref}")
    status = read(path / "status.json")
    if status["status"] != "completed":
        raise ValueError(f"Input run is incomplete: {ref}")
    if status["output_hash"] != artifact_hash(path, required):
        raise ValueError(f"Input output has changed: {ref}")
    return path


def artifact_hash(directory, stage):
    pattern = {
        "gen_scenarios": "scenarios/*.json",
        "simulate": "conversations.json",
        "evaluate": "scores.json",
        "aggregate": "results.json",
    }[stage]
    return fingerprint(
        [(p.name, sha256(p.read_bytes()).hexdigest()) for p in sorted(directory.glob(pattern))]
    )


def model_info(model: Target):
    # No credentials, authorization headers or raw endpoint URLs in run metadata.
    info = model.model_dump(
        mode="json", include={"id", "source", "model", "price_per_token", "cache_price_per_token"}
    )
    info["endpoint_hash"] = fingerprint(model.base_url)
    return info


@dataclass
class Run:
    path: Path
    config: Config
    spec: Benchmark
    metrics: list[CorpusMetric]
    model: Target | None
    inputs: list[Path]
    manifest: dict
    status: Status

    @classmethod
    def prepare(
        cls, root, config, spec, metrics, stage, model_id, refs, experiment, resume=None, *, cases=None
    ):
        parent = root / stage
        model = config.models[model_id] if model_id else None
        if model:
            parent /= model.id
        if resume:
            if not re.fullmatch(r"run-\d{3,}", resume):
                raise ValueError("Expected --resume run-NNN")
            path = parent / resume
            saved = read(path / "manifest.json")
            if not refs:
                refs = saved["inputs"]
        corpus_hash = fingerprint(metrics)
        if len(refs) != len(set(refs)):
            raise ValueError("Duplicate input run")
        if stage in UPSTREAM and not refs:
            raise ValueError(f"{stage} requires an explicit --input or configured run reference")
        if stage == "simulate" and len(refs) != 1:
            raise ValueError("Simulation requires exactly one generation run")
        if stage == "gen_scenarios" and refs:
            raise ValueError("Generation reads the benchmark corpus directly")
        inputs = [checked_input(root, stage, ref, corpus_hash) for ref in refs]
        files = {p.name: p.read_bytes() for p in sorted((PROMPTS / stage).glob("*.txt"))}
        options = getattr(config, stage).model_dump(
            mode="json", exclude={"models", "targets", "scenarios", "conversations", "scores"}
        )
        relevant = [model] if model else []
        if stage == "simulate":
            sim = config.simulate
            relevant.extend(config.models[k] for k in [sim.user_model, *sim.user_model_fallbacks])
        settings = {
            "stage": stage,
            "benchmark": root.name,
            "model": model_id,
            "config": options,
            "models": [model_info(m) for m in relevant],
            "benchmark_config": spec.model_dump(mode="json"),
            "corpus_hash": corpus_hash,
            "inputs": refs,
            "input_hashes": [read(p / "status.json")["output_hash"] for p in inputs],
            "prompts": {k: sha256(v).hexdigest() for k, v in files.items()},
        }
        if cases is not None:
            settings["cases"] = cases
        if resume:
            if saved.get("cases") != cases or any(saved.get(k) != v for k, v in settings.items()):
                raise ValueError("Cannot resume with changed settings, inputs, metrics or prompts")
            for name, data in files.items():
                if (path / "prompts" / stage / name).read_bytes() != data:
                    raise ValueError(f"Prompt snapshot changed: {name}")
            if read(path / "status.json")["status"] == "completed":
                raise ValueError("Completed runs are immutable")
        if config.run.dry_run:
            return None
        if not resume:
            path = allocate(parent)
            (path / ".cache").mkdir()
            (path / "prompts" / stage).mkdir(parents=True)
            for name, data in files.items():
                (path / "prompts" / stage / name).write_bytes(data)
            saved = {
                **settings,
                **experiment,
                "run": path.name,
                "git_commit": revision(),
                "created_at": now(),
            }
            write_json(path / "manifest.json", saved)
            progress = initial_progress(stage, config, spec, len(metrics), inputs)
            if cases is not None:
                progress["scenarios"]["total"] = len(cases)
            write_json(
                path / "status.json",
                {
                    "status": "pending",
                    "started_at": None,
                    "finished_at": None,
                    "updated_at": now(),
                    "progress": progress,
                },
            )
        status = Status(path, config.run.verbose)
        if not resume:
            status.save_cost()
            status.event("run_pending")
        return cls(path, config, spec, metrics, model, inputs, saved, status)

    @contextmanager
    def active(self):
        with (self.path / ".cache" / "lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"Already running: {self.path}") from exc
            self.status.data = read(self.path / "status.json")
            if self.status.data["status"] == "completed":
                raise ValueError("Completed runs are immutable")
            if self.status.data["started_at"]:
                self.status.event("resumed")
            self.status.transition("running")
            try:
                with prompts.snapshot(self.path / "prompts"):
                    yield
                output_hash = artifact_hash(self.path, self.manifest["stage"])
            except (KeyboardInterrupt, asyncio.CancelledError):
                self.status.transition("interrupted")
                raise
            except Exception as exc:
                self.status.transition("failed", error=type(exc).__name__)
                raise
            else:
                self.status.transition("completed", output_hash=output_hash)

    async def map(self, step, items, output, work, workers):
        return await map_rows(
            self.path / ".cache" / step, items, output, work, workers=workers, status=self.status
        )
