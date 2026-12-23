import os
from pathlib import Path

import pytest
import yaml

from lib.config import Config
from lib.models import Scenario

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

STORY = dict(
    topic="map",
    situation="planning a hike",
    user_goal="find a trail",
    story_arc=[dict(development="mention my boots", condition="asked about equipment")],
    resolution="a route is selected",
)
PERSON = dict(identity=dict(name="Jo", description="a teacher"), background="walks on weekends")
EXTRACTION = dict(
    minimum_condition="mc",
    exclusion="ex",
    presence_action="pa",
    absence_action="aa",
    boundary_notes="bn",
    out_of_scope="oos",
)


@pytest.fixture
def scenario():
    return Scenario(**STORY, **PERSON, id="s1", metric_id="m1", demographic="Adult")


@pytest.fixture
def config(tmp_path):
    return Config.model_validate(
        {
            "run": {"benchmarks_dir": str(tmp_path), "output_dir": str(tmp_path / "output")},
            "models": {
                "generator": {},
                "user": {},
                "judge": {},
                "test": {"model": "target", "apikey": "do-not-store"},
                "second": {"model": "target"},
                "fb": {},
                "fb1": {},
                "fb2": {},
            },
            "gen_scenarios": {"models": ["generator"]},
            "simulate": {"targets": ["test"], "user_model": "user", "turns": 2},
            "evaluate": {"models": ["judge"]},
        }
    )


@pytest.fixture
def benchmark(tmp_path: Path):
    root = tmp_path / "example"
    corpus = root / "metrics"
    corpus.mkdir(parents=True)
    (corpus / "trail.md").write_text("""# Suggests a suitable trail

## Definition
Proposes a hiking route.

**Scope.** The user is planning a hike.

## Observation policy
- **Presence.** Suggests a compatible route.
- **Absence.** No route suggested.
- **Boundary.** A vague suggestion does not qualify.
""")
    (root / "benchmark.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "example",
                "corpus_metrics_dir": str(corpus),
                "demographics": ["Adult", "Teen"],
                "generation": {"scenarios_per_metric": 1, "num_samples": 2},
                "desired_presence": {"example__trail": True},
            }
        )
    )
    return root
