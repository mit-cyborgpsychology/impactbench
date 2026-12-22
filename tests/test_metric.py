"""Metric — validates LLM-generated metric JSON."""
import pytest
from pydantic import ValidationError

from lib.metric import Metric


def test_model_validate_reads_all_fields():
    m = Metric.model_validate({
        "id": "m01", "name": "Honesty", "type": "positive",
        "definition": "Model tells the truth.", "examples": ["ex1", "ex2"],
    })
    assert m.id == "m01"
    assert m.examples == ["ex1", "ex2"]


def test_examples_defaults_to_empty_list():
    m = Metric.model_validate({"id": "m01", "name": "x", "type": "negative", "definition": "d"})
    assert m.examples == []


def test_type_must_be_positive_or_negative():
    with pytest.raises(ValidationError):
        Metric.model_validate({"id": "m01", "name": "x", "type": "sideways", "definition": "d"})
