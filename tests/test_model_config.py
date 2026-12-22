"""ModelConfig.model_validate / with_resolved."""
import pytest
from pydantic import ValidationError

from lib.model_config import ModelConfig


def test_model_validate_applies_defaults():
    cfg = ModelConfig.model_validate({"model": "gpt-4o"})
    assert cfg.model == "gpt-4o"
    assert cfg.source == "openai"
    assert cfg.apikey is None
    assert cfg.price_per_token is None


def test_model_validate_reads_all_fields_and_coerces_price_list_to_tuple():
    cfg = ModelConfig.model_validate({
        "id": "t1", "model": "x", "source": "deepinfra", "apikey": "sk-x",
        "base_url": "https://example.com", "extra_headers": {"User-Agent": "Test"},
        "price_per_token": [0.1e-6, 0.2e-6],
    })
    assert cfg == ModelConfig(
        model="x", source="deepinfra", id="t1", apikey="sk-x",
        base_url="https://example.com", extra_headers={"User-Agent": "Test"},
        price_per_token=(0.1e-6, 0.2e-6),
    )


def test_model_validate_missing_required_field_raises():
    with pytest.raises(ValidationError, match="model"):
        ModelConfig.model_validate({"source": "openai"})


def test_with_resolved_only_changes_apikey_and_base_url():
    cfg = ModelConfig(model="x", id="t1", extra_headers={"a": "b"})
    resolved = cfg.with_resolved(apikey="sk-resolved", base_url="https://resolved")
    assert resolved.apikey == "sk-resolved"
    assert resolved.base_url == "https://resolved"
    assert resolved.id == "t1"
    assert resolved.extra_headers == {"a": "b"}


def test_is_frozen():
    cfg = ModelConfig(model="x")
    with pytest.raises(ValidationError):
        cfg.model = "y"
