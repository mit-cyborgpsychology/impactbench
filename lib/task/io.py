from __future__ import annotations
import json
import os
import tempfile
from pathlib import Path
from typing import Callable, TextIO

import yaml


def atomic_write(path: Path, write_fn: Callable[[TextIO], None]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            write_fn(f)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_json(path: Path, value: object) -> None:
    atomic_write(path, lambda f: json.dump(value, f, indent=2))


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text()) or {}


def save_yaml(path: Path, data: dict) -> None:
    atomic_write(path, lambda f: yaml.dump(data, f, allow_unicode=True, sort_keys=False))
