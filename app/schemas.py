"""API request/response schemas.

The response schema is the non-negotiable contract the evaluator checks on every
turn. `recommendations` is empty while clarifying or refusing, and holds 1-10
items once the agent commits to a shortlist.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

TestType = Literal["A", "B", "C", "D", "E", "K", "P", "S"]


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message] = Field(default_factory=list)

    @field_validator("messages")
    @classmethod
    def _non_empty(cls, v: list[Message]) -> list[Message]:
        if not v:
            raise ValueError("messages must contain at least one turn")
        return v


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: TestType


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation] = Field(default_factory=list)
    end_of_conversation: bool = False

    @field_validator("recommendations")
    @classmethod
    def _cap_ten(cls, v: list[Recommendation]) -> list[Recommendation]:
        return v[:10]
