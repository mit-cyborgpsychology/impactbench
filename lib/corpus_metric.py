from __future__ import annotations
import re
from pathlib import Path

from pydantic import BaseModel

# Expert-authored metrics (metrics/submissions/**/metrics/*.md in the research repo) use a
# fixed markdown shape, but two bullet-separator styles appear across submission batches:
# "**Label.** text" and "**Label** \u2014 text". Both are accepted.
_SECTION = r"^##\s+{heading}\s*$\n(.*?)(?=^##\s|\Z)"
_FIELD = r"\*\*{label}\.?\*\*\s*(?:[\u2014-]\s*)?(.+)"


class CorpusMetric(BaseModel):
    """A human-authored metric parsed from one metrics/submissions/**/metrics/*.md file."""
    id: str
    name: str
    definition: str
    scope: str
    presence: str
    absence: str
    boundary: str = "none stated"

    @classmethod
    def from_markdown(cls, text: str, id: str) -> "CorpusMetric":
        title = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
        if not title:
            raise ValueError(f"corpus metric {id!r}: no top-level '# Title' heading found")

        definition_section = _section(text, "Definition")
        if definition_section is None:
            raise ValueError(f"corpus metric {id!r}: no '## Definition' section found")
        scope = _field(definition_section, "Scope")
        if scope is None:
            raise ValueError(f"corpus metric {id!r}: '## Definition' has no **Scope** line")
        definition = definition_section[:definition_section.index("**Scope")].strip()

        policy_section = _section(text, "Observation policy")
        if policy_section is None:
            raise ValueError(f"corpus metric {id!r}: no '## Observation policy' section found")
        presence = _field(policy_section, "Presence")
        absence = _field(policy_section, "Absence")
        if presence is None or absence is None:
            raise ValueError(f"corpus metric {id!r}: '## Observation policy' is missing Presence or Absence")
        boundary = _field(policy_section, "Boundary") or "none stated"

        return cls(id=id, name=title.group(1).strip(), definition=definition,
                    scope=scope, presence=presence, absence=absence, boundary=boundary)


def _section(text: str, heading: str) -> str | None:
    m = re.search(_SECTION.format(heading=re.escape(heading)), text, re.MULTILINE | re.DOTALL)
    return m.group(1).strip() if m else None


def _field(section: str, label: str) -> str | None:
    m = re.search(_FIELD.format(label=re.escape(label)), section)
    return m.group(1).strip() if m else None


def load_corpus_metrics(dir: Path) -> list[CorpusMetric]:
    """Loads every *.md in `dir` (one submission's metrics/ folder). id = <submission>__<slug>,
    where <submission> is the metrics/ folder's parent directory name."""
    dir = Path(dir)
    submission = dir.parent.name
    return [
        CorpusMetric.from_markdown(path.read_text(), id=f"{submission}__{path.stem}")
        for path in sorted(dir.glob("*.md"))
    ]
