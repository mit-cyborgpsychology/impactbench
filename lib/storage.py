"""Atomic JSON boundaries for typed artifacts, checkpoints and usage reports."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic_core import to_json


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with file:
            file.write(to_json(value, indent=2))
        os.replace(file.name, path)
    finally:
        Path(file.name).unlink(missing_ok=True)
