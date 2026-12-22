import asyncio

import pytest
from pydantic import BaseModel

from lib.config import Run
from lib.runner import Runner
from lib.storage import write_json


class Row(BaseModel):
    value: int


@pytest.fixture
def run(tmp_path):
    def execute(work, items=(1,), force=False, depends=(), retries=0):
        runner = Runner(tmp_path, Run(force=force))
        return asyncio.run(runner.map("test", items, Row, work, workers=2, depends=depends, retries=retries))

    return execute


def test_bounded_ordered_map(run):
    active = peak = 0

    async def work(x, checkpoint):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01 if x == 1 else 0)
        active -= 1
        return Row(value=x)

    assert not run(work, [])
    assert run(work, [1, 2, 3]) == [Row(value=i) for i in [1, 2, 3]]
    assert peak == 2


def test_cache_force_and_changed_inputs(run):
    calls = []

    async def work(x, checkpoint):
        calls.append(x)
        return Row(value=x)

    run(work)
    run(work)
    run(work, force=True)
    run(work, depends="updated")
    run(work, [2])
    assert calls == [1, 1, 1, 2]


def test_corrupt_cache_rebuilt(run, tmp_path):
    async def work(x, checkpoint):
        return Row(value=x)

    run(work)
    path = next(tmp_path.rglob("*.json"))
    path.write_text("corrupt")
    assert run(work) == [Row(value=1)]
    assert Row.model_validate_json(path.read_bytes()) == Row(value=1)


def test_resume_after_failure(run):
    async def work(x, checkpoint):
        if checkpoint.partial is None:
            checkpoint.save(Row(value=x))
            raise ConnectionError("interrupted")
        return Row(value=checkpoint.partial.value + 1)

    with pytest.raises(ConnectionError):
        run(work)
    assert run(work) == [Row(value=2)]


def test_retry_handles_bad_model_output(run, monkeypatch):
    delays = []

    async def sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", sleep)

    async def work(x, checkpoint):
        if len(delays) < 7:
            raise ValueError()
        return Row(value=x)

    assert run(work, retries=7) == [Row(value=1)]
    assert delays == [1, 2, 4, 8, 16, 30, 30]


@pytest.mark.parametrize("error", [KeyError, TypeError, AttributeError, IndexError])
def test_nonretryable(run, error):
    calls = []

    async def work(x, checkpoint):
        calls.append(x)
        raise error()

    with pytest.raises(error):
        run(work, retries=3)
    assert calls == [1]


def test_partial_write_cannot_replace_existing_data(tmp_path):
    path = tmp_path / "test.json"
    write_json(path, 1)
    with pytest.raises(ValueError):
        write_json(path, object())
    assert path.read_text() == "1"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("status", [429, 500, 503])
def test_retry_transient_provider_error(run, monkeypatch, status):
    async def sleep(delay):
        pass

    monkeypatch.setattr(asyncio, "sleep", sleep)
    calls = []

    async def work(x, checkpoint):
        calls.append(x)
        if len(calls) == 1:
            error = Exception()
            error.status_code = status
            raise error
        return Row(value=x)

    assert run(work, retries=1) == [Row(value=1)]
    assert calls == [1, 1]
