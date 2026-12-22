"""Usage value semantics."""
from lib.usage import Usage, total


def test_usage_add():
    assert (Usage(1.0, 100, 50) + Usage(0.5, 10, 5)).to_json() == {
        "cost": 1.5, "input_tokens": 110, "output_tokens": 55,
    }


def test_total_mixes_usage_and_json():
    summed = total([Usage(1.0, 2, 3), {"cost": 0.5, "input_tokens": 1, "output_tokens": 1}])
    assert summed.to_json() == {"cost": 1.5, "input_tokens": 3, "output_tokens": 4}


def test_from_json_tolerates_missing_keys():
    assert Usage.from_json(None).to_json() == {"cost": 0.0, "input_tokens": 0, "output_tokens": 0}
    assert Usage.from_json({"cost": 2.0}).to_json() == {"cost": 2.0, "input_tokens": 0, "output_tokens": 0}
