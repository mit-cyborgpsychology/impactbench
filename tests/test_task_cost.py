"""
Cost reporting: correctness under resume and per-phase isolation.

The whole point of the Usage design is that cost is a pure projection of the
work artifacts (the cached rows), not a running counter. These tests pin that.
"""
import json
from lib.usage import Usage
from lib import storage as cost


def test_resume_reports_identical_cost(tmp_path):
    """Reporting the same rows twice (fresh, then resumed-from-cache) gives the same total."""
    rows = [Usage(1.0, 100, 50).to_json() for _ in range(3)]
    path = tmp_path / "cost.json"

    fresh = cost.report(iter(rows), path, "simulate")
    resumed = cost.report(iter(rows), path, "simulate")  # same artifacts, re-summed

    assert fresh.to_json() == resumed.to_json()
    assert json.loads(path.read_text())["simulate"]["cost"] == 3.0


def test_phases_are_isolated(tmp_path):
    """Writing a second phase does not accumulate the first phase's cost."""
    path = tmp_path / "cost.json"
    cost.report([Usage(3.0, 0, 0).to_json()], path, "simulate")
    cost.report([Usage(0.4, 0, 0).to_json()], path, "evaluate")

    data = json.loads(path.read_text())
    assert data["simulate"]["cost"] == 3.0
    assert data["evaluate"]["cost"] == 0.4


def test_report_empty_is_zero(tmp_path):
    path = tmp_path / "cost.json"
    summed = cost.report([], path, "generate")
    assert summed == Usage()
    assert json.loads(path.read_bytes())["generate"]["cache_read_input_tokens"] == 0
