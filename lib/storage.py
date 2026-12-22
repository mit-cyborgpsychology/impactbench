"""Atomic JSON boundaries for typed artifacts, checkpoints and usage reports."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic_core import to_json

from lib.usage import total


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with file:
            file.write(to_json(value, indent=2))
        os.replace(file.name, path)
    finally:
        Path(file.name).unlink(missing_ok=True)


def report(usages, path: Path, phase: str):
    usage = total(usages)
    costs = json.loads(path.read_bytes()) if path.exists() else {}
    costs[phase] = {**usage.to_json(), "phase": phase}
    write_json(path, costs)
    print(
        f"  {phase}: ${usage.cost:.4f}, {usage.input_tokens:,} input "
        f"({usage.cache_read_input_tokens:,} cache read, {usage.cache_creation_input_tokens:,} cache write, "
        f"{usage.uncached_input_tokens:,} uncached, {usage.unreported_input_tokens:,} unreported), "
        f"{usage.output_tokens:,} output"
    )
    return usage
