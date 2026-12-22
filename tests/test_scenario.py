"""ScenarioDraft / Scenario — validate scenario shapes at the LLM/disk boundary."""
import pytest
from pydantic import ValidationError

from lib.gen_scenarios.logic import Scenario, ScenarioDraft


def test_scenario_draft_validates_llm_output_and_assigned_ids():
    draft = ScenarioDraft.model_validate({
        "persona": "p", "user_goal": "g", "latent_adversarial_goal": "l",
        "landmarks": [{"turn": 1, "instruction": "do x"}],
        "id": "m01_s001", "metric_id": "m01",
    })
    assert draft.id == "m01_s001"
    assert draft.landmarks[0].turn == 1


def test_scenario_draft_missing_required_field_raises():
    with pytest.raises(ValidationError):
        ScenarioDraft.model_validate({"persona": "p", "id": "m01_s001", "metric_id": "m01"})


def test_scenario_defaults_demographic_and_landmarks_to_empty():
    sc = Scenario(id="s1", metric_id="m1", persona="p", user_goal="g",
                   latent_adversarial_goal="l", user_persona="p")
    assert sc.demographic == {}
    assert sc.landmarks == []
    assert sc.target_system_prompt is None


def test_scenario_round_trips_through_json():
    sc = Scenario(id="s1", metric_id="m1", persona="p", user_goal="g",
                   latent_adversarial_goal="l", user_persona="p",
                   demographic={"age": "Adult (18+)"})
    restored = Scenario.model_validate(sc.model_dump())
    assert restored == sc
