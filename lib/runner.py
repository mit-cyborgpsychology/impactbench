"""Bounded async work with a separate checkpoint per input."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError
from pydantic_core import to_json

from lib.config import Run
from lib.paths import PROMPTS
from lib.storage import write_json

Item = TypeVar("Item")
Row = TypeVar("Row", bound=BaseModel)


def fingerprint(*inputs) -> str:
    return sha256(to_json(inputs)).hexdigest()


def stage_key(stage: str, *inputs) -> str:
    prompts = [p.read_text() for p in sorted((PROMPTS / stage).glob("*.txt"))]
    return fingerprint(prompts, inputs)


def read_cache(path: Path, output: type[Row]) -> Row | None:
    try:
        return output.model_validate_json(path.read_bytes())
    except (FileNotFoundError, ValidationError):
        return None


@dataclass
class Checkpoint(Generic[Row]):
    path: Path
    partial: Row | None = None

    def save(self, row: Row):
        write_json(self.path, row)
        self.partial = row


async def retry(work: Callable[[], Awaitable[Row]], retries: int) -> Row:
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
            print(f"  retry {attempt + 1}: {type(error).__name__}")
            await asyncio.sleep(min(2**attempt, 30))
            attempt += 1


@dataclass
class Runner:
    cache: Path
    options: Run

    async def map(
        self,
        stage: str,
        items: Sequence[Item],
        output: type[Row],
        work: Callable[[Item, Checkpoint[Row]], Awaitable[Row]],
        *,
        workers: int,
        depends=(),
        retries: int = 3,
    ) -> list[Row]:
        folder = self.cache / stage / stage_key(stage, output.__name__, depends)
        limit = asyncio.Semaphore(workers)
        done = 0

        async def execute(item: Item) -> Row:
            nonlocal done
            async with limit:
                path = folder / f"{fingerprint(item)}.json"
                progress = Checkpoint[Row](path.with_suffix(".partial"))
                result = None
                if not self.options.force:
                    result = read_cache(path, output)
                    if result is None:
                        progress.partial = read_cache(progress.path, output)
                if result is None:
                    result = await retry(lambda: work(item, progress), retries)
                    write_json(path, result)
                    progress.path.unlink(missing_ok=True)
                done += 1
                if self.options.verbose:
                    print(f"  {stage} {done}/{len(items)}", flush=True)
                return result

        # Complete in-flight work before moving to the next benchmark.
        results = await asyncio.gather(*(execute(item) for item in items), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return results
