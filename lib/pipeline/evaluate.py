"""Apply the source observation policy to the visible transcript."""

from pathlib import Path

from pydantic_core import to_json

from lib import llm
from lib.config import Config
from lib.corpus_metric import CorpusMetric
from lib.models import Conversation, Observation, Verdict
from lib.runner import Runner
from lib.storage import report, write_json


async def evaluate(
    directory: Path,
    chats: list[Conversation],
    metrics: list[CorpusMetric],
    config: Config,
    runner: Runner,
) -> list[Verdict]:
    by_id = {metric.id: metric for metric in metrics}

    async def judge(item, _) -> Verdict:
        chat, metric = item
        metadata = chat.model_dump(include=set(Observation.model_fields))
        if not any(msg.role == "assistant" for msg in chat.transcript):
            return Verdict(**metadata, present=None, justification="No assistant response to evaluate.")
        visible = [msg.model_dump(exclude={"reasoning"}) for msg in chat.transcript]
        return await llm.generate(
            config.evaluator_model,
            "evaluate/verdict.txt",
            Verdict,
            system="evaluate/evaluate_system.txt",
            fixed=metadata,
            metric=metric,
            transcript=to_json(visible).decode(),
        )

    verdicts = await runner.map(
        "evaluate",
        [(chat, by_id[chat.metric_id]) for chat in chats],
        Verdict,
        judge,
        workers=config.run.concurrency.evaluate,
        depends=config.evaluator_model,
    )
    write_json(directory / "scores.json", verdicts)
    report((v.usage for v in verdicts), directory / "cost.json", "evaluate")
    return verdicts
