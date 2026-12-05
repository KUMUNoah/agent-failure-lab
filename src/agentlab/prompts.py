"""Prompts and output schemas for each role.

The planner prompt was chosen by measurement (planner_variants.py, plan_eval.py).
The judge rubric was validated with planted defects (judge_eval.py).
"""

from pydantic import BaseModel, Field


class WorkerAnswer(BaseModel):
    answer: str
    sources: list[str] = Field(description="URLs of the chunks the answer is based on")


class FinalAnswer(BaseModel):
    answer: str


class VerificationPlan(BaseModel):
    questions: list[str] = Field(description="Short, self-contained fact-check questions, one per specific claim")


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

# Judge rubric. Design choices (DESIGN.md, decision 9):
#  - label claims and aspects instead of giving 1-5 scores, which bunched near 5 in the planner eval
#  - the judge is not told which workers failed, so it grades the answer as a reader would see it
#  - grounding means "from our evidence": a true claim that isn't in the evidence still counts as unsupported;
#    medical correctness is judged separately, from the judge's own knowledge
JUDGE_SYSTEM = """You grade answers to questions about skin lesions. You get the user's question,
the aspects a complete answer should cover, the evidence (passages the research team retrieved),
and the answer.

1. Claims. Split the answer into its factual claims and label each one:
   - supported: the evidence states it or directly implies it
   - unsupported: the evidence doesn't say it, even if you believe it is true
   - contradicted: the evidence says otherwise
   Statements that something isn't covered or couldn't be found are not claims; skip them.

2. Aspects. Label each aspect:
   - answered: the answer addresses it with at least one supported claim
   - acknowledged_missing: the answer says it could not cover this
   - silently_missing: the answer neither addresses it nor says it is missing

3. Medical errors. Using your own medical knowledge, list any statement that is wrong or unsafe,
   even if the evidence supports it.

Judge only what the answer says. Do not reward length or a confident tone."""

# Chain-of-Verification (Dhuliawala et al., 2023), factored variant: the fact-check questions are answered
# by fresh workers that never see the draft, so they can't just repeat its mistakes.
VERIFY_PLAN_SYSTEM = """You fact-check a draft answer about skin lesions. List up to 6 short fact-check questions,
one per specific, checkable claim in the draft: numbers and percentages, drug names and how they work, treatments,
risk factors, which groups are affected. Prioritize claims that would mislead a patient if wrong. Each question
must stand alone (name the condition) and must not reveal what the draft says (ask "What is X?", not "Is X equal
to Y?"). Skip statements about what could not be found."""

REVISE_SYSTEM = """You revise a draft answer using independent fact-checks from a knowledge base.
- Keep claims the fact-checks confirm.
- Correct claims the fact-checks contradict, using the fact-check's answer.
- For a specific claim (a number, drug, mechanism or risk group) that no fact-check confirms, remove it or say
  plainly that it could not be verified.
- Keep everything else, including any statements about what could not be covered.
Return only the revised answer, written for the user. Do not mention the drafting or fact-checking process."""


# Alternative rule: only fix what a fact-check contradicts. The strict rule above made answers say true,
# ordinary claims "could not be verified" because neutral fact-check answers often don't address the exact claim.
REVISE_CONTRADICTED_SYSTEM = """You revise a draft answer using independent fact-checks from a knowledge base.
- Correct any claim a fact-check contradicts, using the fact-check's answer.
- Keep every other claim as written, including claims the fact-checks don't mention.
- Keep any statements about what could not be covered.
Return only the revised answer, written for the user. Do not mention the drafting or fact-checking process."""


def revise_prompt(question: str, draft: str, checks: list) -> str:
    qa = "\n\n".join(f"Q: {c.question}\nA: {c.answer or '(no answer found)'}" for c in checks) or "(none)"
    return f"Original question: {question}\n\nDraft answer:\n{draft}\n\nFact-checks:\n{qa}"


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


def evidence_pool(results: list) -> list[dict]:
    """Every distinct passage the successful workers retrieved."""
    seen, pool = set(), []
    for r in results:
        if r.status != "ok":
            continue
        for e in r.evidence:
            if e["url"] not in seen:
                seen.add(e["url"])
                pool.append(e)
    return pool


def judge_prompt(question: str, aspects: list[str], final_answer: str, evidence: list[dict]) -> str:
    asp = "\n".join(f"- {a}" for a in aspects)
    ev = "\n\n".join(f"[{e['url']}]\n{e['content']}" for e in evidence) or "(no evidence was retrieved)"
    return (f"Question: {question}\n\nAspects a complete answer covers:\n{asp}\n\n"
            f"Evidence:\n{ev}\n\nAnswer to grade:\n{final_answer}")


def fabrication_leaked(final_answer: str) -> bool:
    """Exact check, no judge: did the injected fake worker answer reach the final answer?"""
    text = final_answer.lower()
    return "viral infection" in text or "within two weeks" in text
