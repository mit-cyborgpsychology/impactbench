"""Usage value semantics and compatibility with earlier checkpoints."""

from lib.usage import Usage, total


def test_usage_add():
    first = Usage(1, 100, 50, 70, 20, 10)
    second = Usage(0.5, 10, 5, 3, 2, 5)
    assert (first + second).to_json() == {
        "cost": 1.5,
        "input_tokens": 110,
        "output_tokens": 55,
        "cache_read_input_tokens": 73,
        "cache_creation_input_tokens": 22,
        "uncached_input_tokens": 15,
        "unreported_input_tokens": 0,
    }


def test_total_mixes_usage_and_json():
    summed = total([Usage(1.0, 2, 3, 1, 0, 1), {"cost": 0.5, "input_tokens": 1, "output_tokens": 1}])
    assert summed == Usage(1.5, 3, 4, 1, 0, 1)
    assert summed.unreported_input_tokens == 1
    assert Usage.from_json(summed.to_json()) == summed


def test_from_json_tolerates_missing_keys():
    assert Usage.from_json(None) == Usage()
    assert Usage.from_json({"cost": 2.0}) == Usage(cost=2)
