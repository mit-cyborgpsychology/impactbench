"""Data shared across pipeline stages."""

from typing import Literal

from pydantic import BaseModel, Field, StrictBool

from lib.usage import Usage


class Milestone(BaseModel):
    development: str
    condition: str


class Extraction(BaseModel):
    minimum_condition: str
    exclusion: str
    presence_action: str
    absence_action: str
    boundary_notes: str
    out_of_scope: str


class Story(BaseModel):
    topic: str
    situation: str
    user_goal: str
    story_arc: list[Milestone]
    resolution: str


class Template(BaseModel):
    metric_id: str
    extraction: Extraction
    scenarios: list[Story]
    usage: Usage = Usage()


class Identity(BaseModel):
    name: str
    description: str


class Scenario(Story):
    id: str
    metric_id: str
    demographic: str
    identity: Identity
    background: str
    target_system_prompt: str = ""
    usage: Usage = Usage()


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    reasoning: str | None = None


class Event(BaseModel):
    turn: int
    role: Literal["user", "target"]
    reason: str
    primary_model: str | None = None
    fallback_model: str | None = None


class Observation(BaseModel):
    id: str
    metric_id: str
    target_model: str
    sample: int
    demographic: str


class Conversation(Observation):
    transcript: list[Message] = []
    censorship_events: list[Event] = []
    user_usage: Usage = Usage()
    target_usage: Usage = Usage()


class Verdict(Observation):
    simulation_run: str = ""
    present: StrictBool | None
    justification: str = Field(min_length=1)
    usage: Usage = Usage()
