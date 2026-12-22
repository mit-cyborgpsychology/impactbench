"""Research settings live in benchmark.yaml. Provider and execution settings live in config.yaml."""

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator

from lib.model_config import ModelConfig
from lib.paths import BENCHMARKS, CACHE, ROOT


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @classmethod
    def load(cls, path: Path):
        return cls.model_validate(yaml.safe_load(path.read_text()))


class Concurrency(Settings):
    gen_scenarios: PositiveInt = 5
    gen_scenarios_instantiate: PositiveInt | None = None
    simulate: PositiveInt = 10
    evaluate: PositiveInt = 20


class Run(Settings):
    force: bool = False
    dry_run: bool = False
    verbose: bool = False
    concurrency: Concurrency = Concurrency()
    benchmarks_dir: Path = BENCHMARKS
    cache_dir: Path = CACHE
    demographic_filter: str | None = None

    @field_validator("benchmarks_dir", "cache_dir")
    @classmethod
    def from_root(cls, path: Path) -> Path:
        return ROOT / path


class Simulation(Settings):
    turns: PositiveInt = 6
    num_samples: PositiveInt = 1


class Target(ModelConfig):
    id: str = Field(pattern=r"^[a-zA-Z0-9_][a-zA-Z0-9._-]*$")


class Config(Settings):
    run: Run = Run()
    gen_model: ModelConfig
    user_model: ModelConfig
    user_model_fallbacks: list[ModelConfig] = []
    evaluator_model: ModelConfig
    targets: list[Target] = Field(min_length=1)
    generation: Simulation = Simulation()
    perfunctory: bool = False

    @field_validator("targets")
    @classmethod
    def distinct_targets(cls, targets: list[Target]) -> list[Target]:
        if len({t.id for t in targets}) != len(targets):
            raise ValueError("Duplicate target id")
        return targets


def slug(text: str) -> str:
    return re.sub(r"[^\w]+", "-", text.lower()).strip("-")


class Generation(Settings):
    scenarios_per_metric: PositiveInt
    turns: PositiveInt | None = None
    num_samples: PositiveInt | None = None


class Benchmark(Settings):
    name: str
    corpus_metrics_dir: Path
    demographics: list[str] = Field(min_length=1)
    generation: Generation
    # A missing direction means we can measure occurrence only.
    desired_presence: dict[str, bool] = {}

    @field_validator("demographics")
    @classmethod
    def distinct_labels(cls, labels: list[str]) -> list[str]:
        slugs = {slug(label) for label in labels}
        if "" in slugs or len(slugs) != len(labels):
            raise ValueError("Demographic labels must have distinct, nonempty filename slugs")
        return labels
