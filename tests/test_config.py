"""config.demographic_filter / user_model_fallbacks."""
from lib.config import demographic_filter, user_model_fallbacks


def test_demographic_filter_absent_returns_empty():
    assert demographic_filter({}) == {}
    assert demographic_filter({"run": {}}) == {}


def test_demographic_filter_reads_run_key():
    cfg = {"run": {"demographic_filter": {"age": "Child or teenager (6-17)"}}}
    assert demographic_filter(cfg) == {"age": "Child or teenager (6-17)"}


def test_user_model_fallbacks_absent_returns_empty_list():
    assert user_model_fallbacks({}) == []


def test_user_model_fallbacks_reads_top_level_key():
    fallbacks = [{"model": "a"}, {"model": "b"}]
    assert user_model_fallbacks({"user_model_fallbacks": fallbacks}) == fallbacks
