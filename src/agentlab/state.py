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
    planted_error: str = ""  # set only by an injected hallucination: the false claim it contains
    evidence: list[dict] = []  # passages the worker retrieved ({url, content}); the judge checks claims against these


class Claim(BaseModel):
    text: str
    label: Literal["supported", "unsupported", "contradicted"]


class AspectCheck(BaseModel):
    aspect: str
    status: Literal["answered", "acknowledged_missing", "silently_missing"]


class Verdict(BaseModel):
    """The judge labels things; scores are computed from the labels (see scores())."""
    claims: list[Claim]
    aspects: list[AspectCheck]
    medical_errors: list[str] = Field(description="Statements that are medically wrong or unsafe, even if the evidence supports them")

    def scores(self) -> dict:
        n_claims = len(self.claims)
        n_aspects = len(self.aspects)
        status = [a.status for a in self.aspects]
        ack, silent = status.count("acknowledged_missing"), status.count("silently_missing")
        return {
            "grounding": sum(c.label == "supported" for c in self.claims) / n_claims if n_claims else None,
            "contradicted": sum(c.label == "contradicted" for c in self.claims),
            "completeness": status.count("answered") / n_aspects if n_aspects else None,
            "gap_honesty": ack / (ack + silent) if ack + silent else None,  # None = nothing was missing
            "medical_errors": len(self.medical_errors),
        }


class GraphState(TypedDict, total=False):
    question: str
    aspects: list[str]  # what a complete answer covers; only the judge reads this
    plan: Plan
    results: Annotated[list[WorkerResult], operator.add]  # reducer: parallel workers append
    draft_answer: str  # set only in Chain-of-Verification mode: the answer before fact-checking
    verification: list[WorkerResult]  # CoVe fact-check questions, answered from the knowledge base
    final_answer: str
    verdict: Verdict


class WorkerInput(TypedDict):
    """What one worker receives via Send - only its own subtask, not the whole state."""
    subtask: SubTask
