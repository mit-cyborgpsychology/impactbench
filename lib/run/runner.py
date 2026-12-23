"""Bounded async work with a separate checkpoint per input."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError
from pydantic_core import to_json

from lib.run.status import Status
from lib.storage import write_json

Item = TypeVar("Item")
Row = TypeVar("Row", bound=BaseModel)


def fingerprint(*inputs) -> str:
    return sha256(to_json(inputs)).hexdigest()


def read_cache(path: Path, output: type[Row]) -> Row | None:
    try:
        return output.model_validate_json(path.read_bytes())
    except (FileNotFoundError, ValidationError):
        return None


@dataclass
class Checkpoint(Generic[Row]):
    path: Path
    partial: Row | None = None

    on_save: Callable | None = None

    def save(self, row: Row):
        write_json(self.path, row)
        self.partial = row
        if self.on_save:
            self.on_save(row)


async def retry(work: Callable[[], Awaitable[Row]], retries: int, on_retry: Callable) -> Row:
    attempt = 0
    while True:
        try:
            return await work()
        except Exception as error:
            status = getattr(error, "status_code", None)
            transient = status in (408, 429) or isinstance(status, int) and status >= 500
            retryable = isinstance(error, (ValueError, RuntimeError, TimeoutError, ConnectionError))
            if attempt >= retries or not (transient or retryable):
                raise
            on_retry(attempt + 1, type(error).__name__)
            await asyncio.sleep(min(2**attempt, 30))
            attempt += 1


async def run_row(
    folder: Path,
    item: Item,
    output: type[Row],
    work: Callable[[Item, Checkpoint[Row]], Awaitable[Row]],
    *,
    status: Status | None = None,
    retries: int = 3,
) -> Row:
    step = folder.name
    key = fingerprint(item)
    path = folder / f"{key}.json"

    def charge(row):
        if status:
            status.charge(step, key, row)

    def on_retry(attempt, error):
        if status:
            status.event("retry", step=step, row=key, attempt=attempt, error=error)

    try:
        result = read_cache(path, output)
        hit = result is not None
        if result is None:
            partial = path.with_suffix(".partial")
            progress = Checkpoint(partial, read_cache(partial, output), charge)
            if progress.partial is not None:
                charge(progress.partial)
            result = await retry(lambda: work(item, progress), retries, on_retry)
            write_json(path, result)
            partial.unlink(missing_ok=True)
        charge(result)
    except Exception as exc:
        if status:
            status.finish_row(step, key, "failed", error=type(exc).__name__)
        raise
    if status:
        status.finish_row(step, key, "cached" if hit else "completed")
    return result


async def map_rows(
    folder: Path,
    items: Sequence[Item],
    output: type[Row],
    work: Callable[[Item, Checkpoint[Row]], Awaitable[Row]],
    *,
    workers: int,
    status: Status | None = None,
    retries: int = 3,
) -> list[Row]:
    step = folder.name
    limit = asyncio.Semaphore(workers)
    if status:
        status.start(step, len(items))

    async def execute(item: Item) -> Row:
        async with limit:
            return await run_row(folder, item, output, work, status=status, retries=retries)

    results = await asyncio.gather(*(execute(item) for item in items), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    if status:
        status.event("step_completed", step=step)
    return results
