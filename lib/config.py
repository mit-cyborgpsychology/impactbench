"""Research settings live in benchmark.yaml. Provider and execution settings live in config.yaml."""

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator, model_validator

from lib.model_config import ModelConfig
from lib.paths import BENCHMARKS, ROOT


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @classmethod
    def load(cls, path: Path):
        return cls.model_validate(yaml.safe_load(path.read_text()))


class Options(Settings):
    dry_run: bool = False
    verbose: bool = False
    model_parallelism: PositiveInt = 1
    benchmarks_dir: Path = BENCHMARKS
    output_dir: Path = ROOT / "output"

    @field_validator("benchmarks_dir", "output_dir")
    @classmethod
    def from_root(cls, path: Path) -> Path:
        return ROOT / path


class Generators(Settings):
    models: list[str] = Field(min_length=1)
    concurrency: PositiveInt = 5
    instantiate_concurrency: PositiveInt | None = None


class Simulation(Settings):
    scenarios: str | None = None
    user_model: str
    user_model_fallbacks: list[str] = []
    targets: list[str] = Field(min_length=1)
    concurrency: PositiveInt = 10
    turns: PositiveInt = 6
    num_samples: PositiveInt = 1
    perfunctory: bool = False
    demographic_filter: str | None = None


class Evaluation(Settings):
    models: list[str] = Field(min_length=1)
    conversations: list[str] = []
    concurrency: PositiveInt = 20


class Aggregation(Settings):
    scores: list[str] = []


class Target(ModelConfig):
    id: str = Field(pattern=r"^[a-zA-Z0-9_][a-zA-Z0-9._-]*$")


class Config(Settings):
    run: Options = Options()
    models: dict[str, Target]
    gen_scenarios: Generators
    simulate: Simulation
    evaluate: Evaluation
    aggregate: Aggregation = Aggregation()

    @field_validator("models", mode="before")
    @classmethod
    def register(cls, entries):
        return {key: {"model": key, **values, "id": key} for key, values in entries.items()}

    @model_validator(mode="after")
    def validate_roles(self):
        sim = self.simulate
        for group in (
            self.gen_scenarios.models,
            sim.targets,
            self.evaluate.models,
            [sim.user_model, *sim.user_model_fallbacks],
        ):
            if len(set(group)) != len(group):
                raise ValueError(f"Duplicate model in {group}")
            if missing := set(group) - self.models.keys():
                raise ValueError(f"Unregistered models: {sorted(missing)}")
        return self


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
