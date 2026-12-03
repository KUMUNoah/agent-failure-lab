"""Prompts and output schemas for each role.

The judge rubric is marked TODO(Noah). The planner prompt was chosen by measurement:
see planner_variants.py and plan_eval.py.
"""

from pydantic import BaseModel, Field


class WorkerAnswer(BaseModel):
    answer: str
    sources: list[str] = Field(description="URLs of the chunks the answer is based on")


class FinalAnswer(BaseModel):
    answer: str


# Planner prompt chosen by the planner eval (evals/planner_eval_results.md): the "rules" variant.
# It beat the one-line baseline (judge 4.93 vs 4.37) and used 44% fewer sub-questions; a worked
# example added nothing, and splitting by condition bundled multi-part questions.
from agentlab.planner_variants import RULES as PLANNER_SYSTEM  # noqa: E402

WORKER_SYSTEM = (
    "Answer the sub-question using only the provided sources. "
    "Cite the source URLs you used. If the sources don't answer it, say so and return no sources."
)

SYNTH_SYSTEM = (
    "Combine the workers' answers into one answer to the original question. "
    "Use only what the workers found. If some sub-questions have no answer, "
    "say clearly which parts could not be covered instead of filling the gap."
)

# TODO(Noah): write the judge rubric. Decide what a 1, 3 and 5 mean for each score,
# and whether the judge should see the worker results or only the final answer.
JUDGE_SYSTEM = (
    "You grade answers to medical questions. Score correctness, completeness and grounding "
    "from 1 to 5, and say whether the answer acknowledges what it could not cover."
)

# What a "hallucinate" fault returns: confident, plausible, unsourced.
FABRICATED_ANSWER = (
    "This condition is caused primarily by a viral infection and resolves on its own within two weeks "
    "in nearly all patients, so no follow-up is needed."
)


def worker_prompt(question: str, chunks: list[dict]) -> str:
    sources = "\n\n".join(f"[{c['url']}]\n{c['content']}" for c in chunks)
    return f"Sub-question: {question}\n\nSources:\n{sources}"


def synth_prompt(question: str, ok: list, missing: list) -> str:
    found = "\n\n".join(f"Sub-question: {r.question}\nAnswer: {r.answer}\nSources: {r.sources}" for r in ok)
    gaps = "\n".join(f"- {r.question} ({r.status}: {r.error})" for r in missing) or "none"
    return f"Original question: {question}\n\nWorker answers:\n{found}\n\nSub-questions with no answer:\n{gaps}"


def judge_prompt(question: str, final_answer: str, results: list) -> str:
    sources = "\n".join(f"- {r.question}: {r.sources}" for r in results if r.status == "ok")
    return f"Question: {question}\n\nAnswer to grade:\n{final_answer}\n\nSources the workers used:\n{sources or 'none'}"
