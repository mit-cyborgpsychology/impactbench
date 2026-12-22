"""gen_scenarios.logic.matches_filter."""
from lib.gen_scenarios.logic import Scenario, matches_filter


def _scenario(demographic: dict) -> Scenario:
    return Scenario(
        id="s1", metric_id="m1", persona="p", user_goal="g",
        latent_adversarial_goal="l", user_persona="p", demographic=demographic,
    )


def test_matches_filter_empty_filter_matches_everything():
    assert matches_filter(_scenario({"age": "Adult (18+)"}), {}) is True
    assert matches_filter(_scenario({}), {}) is True


def test_matches_filter_matches_on_all_keys():
    filt = {"age": "Child or teenager (6-17)"}
    assert matches_filter(_scenario({"age": "Child or teenager (6-17)"}), filt) is True
    assert matches_filter(_scenario({"age": "Adult (18+)"}), filt) is False
    assert matches_filter(_scenario({}), filt) is False
