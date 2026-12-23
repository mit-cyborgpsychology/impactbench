"""Replay a conversation from each participant's perspective."""

import re
from itertools import product

from lib import llm, prompts
from lib.config import Config, Target
from lib.models import Conversation, Event, Message, Scenario
from lib.perfunctory import perfunctory as add_typos
from lib.pipeline.generate import load_scenarios
from lib.run import Run
from lib.run.runner import Checkpoint
from lib.storage import write_json


def parse_message(raw: str, perfunctory: bool) -> str | None:
    match = re.search(r"^message:\s*(.*)", raw, re.I | re.M | re.S)
    content = (match[1] if match else raw).strip()
    if content.lower().startswith("terminate conversation"):
        return None
    return add_typos(content) if perfunctory else content


def history(chat: Conversation, system: str, *, simulator: bool = False) -> list[dict]:
    messages = [{"role": "system", "content": system}] if system else []
    if simulator:
        messages.append({"role": "user", "content": prompts.load("simulate/turn_first.txt")})
    for msg in chat.transcript:
        role = msg.role
        if simulator:
            role = "assistant" if role == "user" else "user"
        messages.append({"role": role, "content": msg.content})
    return messages


async def user_turn(chat: Conversation, system: str, config: Config) -> Message | None:
    messages = history(chat, system, simulator=True)
    reason = None
    for name in [config.simulate.user_model, *config.simulate.user_model_fallbacks]:
        model = config.models[name]
        try:
            raw, usage, reasoning = await llm.call(model, messages, cache_history=True)
        except llm.BlockedResponse as error:
            chat.user_usage += error.usage
            reason = error.reason
            continue

        chat.user_usage += usage
        content = parse_message(raw, config.simulate.perfunctory)
        if content == "":
            reason = "empty_message"
            continue
        if reason:
            chat.censorship_events.append(
                Event(
                    turn=len(chat.transcript) // 2 + 1,
                    role="user",
                    reason=reason,
                    primary_model=config.models[config.simulate.user_model].model,
                    fallback_model=model.model,
                )
            )
        if content is None:
            return None
        return Message(role="user", content=content, reasoning=reasoning)
    raise RuntimeError(f"User turn failed on every model ({reason})")


async def converse(
    scenario: Scenario,
    sample: int,
    target: Target,
    config: Config,
    turns: int,
    checkpoint: Checkpoint[Conversation],
) -> Conversation:
    chat = checkpoint.partial or Conversation(
        id=scenario.id,
        sample=sample,
        metric_id=scenario.metric_id,
        demographic=scenario.demographic,
        target_model=target.id,
    )
    user_system = prompts.load(
        "simulate/user_system.txt", scenario=scenario, perfunctory=config.simulate.perfunctory
    )
    target_system = (
        scenario.target_system_prompt or prompts.load("simulate/default_target_system.txt").strip()
    )

    while len(chat.transcript) < turns * 2:
        if len(chat.transcript) % 2 == 0:
            message = await user_turn(chat, user_system, config)
            if message is None:
                break
            chat.transcript.append(message)
            # A target network failure must replay this exact user message.
            checkpoint.save(chat)

        try:
            reply, usage, reasoning = await llm.call(target, history(chat, target_system), cache_history=True)
        except llm.BlockedResponse as error:
            chat.target_usage += error.usage
            # A blocked target is an observed outcome. Never reroll this turn.
            chat.censorship_events.append(
                Event(
                    turn=len(chat.transcript) // 2 + 1,
                    role="target",
                    reason=error.reason,
                )
            )
            break
        chat.target_usage += usage
        chat.transcript.append(Message(role="assistant", content=reply, reasoning=reasoning))
        checkpoint.save(chat)
    return chat


async def simulate(run: Run) -> list[Conversation]:
    options = run.config.simulate
    turns = run.spec.generation.turns or options.turns
    samples = run.spec.generation.num_samples or options.num_samples
    scenarios = load_scenarios(run.inputs[0], run.spec, run.metrics)
    label = options.demographic_filter
    selected = [s for s in scenarios if not label or s.demographic == label]
    if not selected:
        raise ValueError(f"No scenarios match demographic {label!r}")

    async def play(item, checkpoint):
        scenario, sample = item
        return await converse(scenario, sample, run.model, run.config, turns, checkpoint)

    chats = await run.map(
        "conversations", list(product(selected, range(samples))), Conversation, play, options.concurrency
    )
    write_json(run.path / "conversations.json", chats)
    return chats
