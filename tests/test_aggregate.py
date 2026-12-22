import pytest
from pydantic import ValidationError

from lib.models import Verdict
from lib.pipeline.aggregate import summarize


def verdict(present, metric="a"):
    return Verdict(
        present=present,
        id="s",
        sample=0,
        demographic="Adult",
        metric_id=metric,
        target_model="t",
        justification="example",
    )


def test_presence_and_pass_have_separate_denominators():
    rows = [verdict(True), verdict(False, "b"), verdict(True, "c"), verdict(None)]
    assert summarize(rows, {"a": True, "b": False}) == {
        "presence_rate": 0.6667,
        "n_total": 4,
        "n_scored": 3,
        "n_present": 2,
        "pass_rate": 1.0,
        "n_passed": 2,
        "n_directed": 2,
    }


def test_no_polarity_is_neutral():
    stats = summarize([verdict(False)], {})
    assert stats["presence_rate"] == 0
    assert stats["pass_rate"] is None


def test_unscored():
    stats = summarize([verdict(None)], {"a": False})
    assert stats["presence_rate"] is None
    assert stats["pass_rate"] is None


def test_no_coercion():
    with pytest.raises(ValidationError):
        verdict("false")
