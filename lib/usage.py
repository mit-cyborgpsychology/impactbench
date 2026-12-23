"""Immutable usage totals. Input includes cache reads and writes exactly once."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

from pydantic import model_serializer


@dataclass(frozen=True)
class Usage:
    cost: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    uncached_input_tokens: int = 0

    @property
    def unreported_input_tokens(self) -> int:
        """Old checkpoints and providers without a cache breakdown."""
        return (
            self.input_tokens
            - self.cache_read_input_tokens
            - self.cache_creation_input_tokens
            - self.uncached_input_tokens
        )

    @model_serializer(mode="wrap")
    def serialize_row(self, handler):
        # Scenario and conversation JSON also determines the downstream cache
        # key. Keep older rows byte-compatible when no breakdown is available.
        if self.unreported_input_tokens == self.input_tokens:
            return {"cost": self.cost, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens}
        return handler(self)

    def __add__(self, other: Usage) -> Usage:
        return Usage(*(getattr(self, f.name) + getattr(other, f.name) for f in fields(self)))

    def __sub__(self, other: Usage) -> Usage:
        return Usage(*(getattr(self, f.name) - getattr(other, f.name) for f in fields(self)))

    def to_json(self) -> dict:
        return {
            **asdict(self),
            "cost": round(self.cost, 6),
            "unreported_input_tokens": self.unreported_input_tokens,
        }

    @classmethod
    def from_json(cls, data: dict | None) -> Usage:
        data = data or {}
        return cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data})


def total(usages) -> Usage:
    return sum((u if isinstance(u, Usage) else Usage.from_json(u) for u in usages), Usage())
