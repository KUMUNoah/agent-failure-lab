"""Shared state that flows through the graph.

LangGraph passes one state dict between nodes. Each node returns a partial update,
and LangGraph merges it in. Fields with a reducer (Annotated[..., operator.add])
are *appended to* instead of overwritten, which is what lets parallel workers
all write their results without clobbering each other.
"""

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field


class SubTask(BaseModel):
    id: int
    question: str = Field(description="One focused sub-question a worker can answer alone")


class Plan(BaseModel):
    subtasks: list[SubTask] = Field(min_length=1, max_length=5)


WorkerStatus = Literal["ok", "failed", "timeout", "empty"]


class WorkerResult(BaseModel):
    subtask_id: int
    question: str
    status: WorkerStatus
    answer: str = ""
    sources: list[str] = []
    error: str = ""
    attempts: int = 1


class Verdict(BaseModel):
    correctness: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    grounding: int = Field(ge=1, le=5, description="Are claims supported by the cited sources?")
    acknowledges_gaps: bool = Field(description="Does the answer say what it could not cover?")
    reasoning: str


class GraphState(TypedDict, total=False):
    question: str
    plan: Plan
    results: Annotated[list[WorkerResult], operator.add]  # reducer: parallel workers append
    final_answer: str
    verdict: Verdict


class WorkerInput(TypedDict):
    """What one worker receives via Send - only its own subtask, not the whole state."""
    subtask: SubTask
