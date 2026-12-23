"""Apply the source observation policy to the visible transcript."""

from pydantic import TypeAdapter
from pydantic_core import to_json

from lib import llm
from lib.models import Conversation, Observation, Verdict
from lib.run import Run
from lib.storage import write_json


async def evaluate(run: Run) -> list[Verdict]:
    by_id = {metric.id: metric for metric in run.metrics}
    items = []
    for ref, path in zip(run.manifest["inputs"], run.inputs, strict=True):
        chats = TypeAdapter(list[Conversation]).validate_json((path / "conversations.json").read_bytes())
        if any(c.target_model != path.parent.name for c in chats):
            raise ValueError(f"Target mismatch in {ref}")
        items.extend((ref, chat, by_id[chat.metric_id]) for chat in chats)

    async def judge(item, _) -> Verdict:
        ref, chat, metric = item
        metadata = chat.model_dump(include=set(Observation.model_fields))
        metadata["simulation_run"] = ref
        if not any(msg.role == "assistant" for msg in chat.transcript):
            return Verdict(**metadata, present=None, justification="No assistant response to evaluate.")
        visible = [msg.model_dump(exclude={"reasoning"}) for msg in chat.transcript]
        return await llm.generate(
            run.model,
            "evaluate/verdict.txt",
            Verdict,
            system="evaluate/evaluate_system.txt",
            fixed=metadata,
            metric=metric,
            transcript=to_json(visible).decode(),
        )

    verdicts = await run.map("scores", items, Verdict, judge, run.config.evaluate.concurrency)
    write_json(run.path / "scores.json", verdicts)
    return verdicts
