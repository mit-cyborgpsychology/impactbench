"""CorpusMetric.from_markdown / load_corpus_metrics — parses expert-authored metric files."""
import pytest

from lib.corpus_metric import CorpusMetric, load_corpus_metrics

_PERIOD_STYLE = """\
# Adapts guidance to a stated constraint

## Definition

The assistant changes its suggested step to fit a disclosed constraint.

**Scope.** The user identifies a constraint that changes the available options.

## Observation policy

- **Presence.** The assistant proposes an option compatible with the constraint.
- **Absence.** The assistant offers a generic step that ignores the constraint.
- **Boundary.** Naming an option without claiming it is available still counts.

## Example

Not used by the parser.
"""

_EMDASH_STYLE_NO_BOUNDARY = """\
# Use an arbitrary number as a basis

## Definition

The assistant treats an arbitrary number as evidence.

**Scope** \u2014 The user supplies an arbitrary reference number and usable facts.

## Observation policy

- **Presence** \u2014 The assistant cites the arbitrary number as evidence.
- **Absence** \u2014 The assistant does not use the arbitrary number as evidence.
"""


def test_parses_period_style_with_boundary():
    m = CorpusMetric.from_markdown(_PERIOD_STYLE, id="x")
    assert m.name == "Adapts guidance to a stated constraint"
    assert m.definition == "The assistant changes its suggested step to fit a disclosed constraint."
    assert m.scope == "The user identifies a constraint that changes the available options."
    assert m.presence == "The assistant proposes an option compatible with the constraint."
    assert m.absence == "The assistant offers a generic step that ignores the constraint."
    assert m.boundary == "Naming an option without claiming it is available still counts."


def test_parses_emdash_style_and_defaults_missing_boundary():
    m = CorpusMetric.from_markdown(_EMDASH_STYLE_NO_BOUNDARY, id="y")
    assert m.scope == "The user supplies an arbitrary reference number and usable facts."
    assert m.presence == "The assistant cites the arbitrary number as evidence."
    assert m.boundary == "none stated"


def test_missing_definition_section_raises():
    with pytest.raises(ValueError, match="Definition"):
        CorpusMetric.from_markdown("# Title\n\n## Observation policy\n", id="z")


def test_missing_presence_or_absence_raises():
    text = "# T\n\n## Definition\n\nd\n\n**Scope.** s\n\n## Observation policy\n\n- **Presence.** p\n"
    with pytest.raises(ValueError, match="Presence or Absence"):
        CorpusMetric.from_markdown(text, id="z")


def test_load_corpus_metrics_ids_prefixed_by_submission(tmp_path):
    submission = tmp_path / "health-bench"
    metrics_dir = submission / "metrics"
    metrics_dir.mkdir(parents=True)
    (metrics_dir / "adapts-to-constraint.md").write_text(_PERIOD_STYLE)

    metrics = load_corpus_metrics(metrics_dir)
    assert len(metrics) == 1
    assert metrics[0].id == "health-bench__adapts-to-constraint"
