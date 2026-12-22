from __future__ import annotations
from typing import Literal

from pydantic import BaseModel


class Metric(BaseModel):
    id: str
    name: str
    type: Literal["positive", "negative"]
    definition: str
    examples: list[str] = []
