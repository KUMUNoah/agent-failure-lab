"""The multi-agent graph:  planner -> N parallel workers -> synthesizer -> judge

    START -> planner --Send x N--> worker (parallel) -> synthesizer -> judge -> END

Failure policies (the variable in the experiment) decide what a worker does when it fails:
  - fail_fast:  first failure aborts the whole run (no answer)
  - retry:      retry the worker up to MAX_ATTEMPTS, then give up on that subtask
  - partial:    keep going with whatever succeeded; tell the synthesizer what's missing
  - validated:  partial + reject worker answers with no sources (catches silent hallucination)
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agentlab import prompts
from agentlab.faults import FaultConfig, InjectedCrash, InjectedTimeout
from agentlab.llm import WORKER_MODEL
from agentlab.state import GraphState, Plan, Verdict, WorkerInput, WorkerResult

Policy = Literal["fail_fast", "retry", "partial", "validated"]
MAX_ATTEMPTS = 3


class RunAborted(Exception):
    """Raised under fail_fast when any worker fails."""


def build_graph(llm, search: Callable[[str], list[dict]], faults: FaultConfig, policy: Policy, run_id: int = 0,
                with_judge: bool = True, fake_answer: Callable[[str, list[dict]], tuple[str, str]] | None = None,
                verify: bool = False, verify_search: Callable[[str], list[dict]] | None = None,
                revise_rule: Literal["strict", "contradicted"] = "strict"):
    """fake_answer(sub_question, retrieved_chunks) -> (answer, false_claim) makes realistic hallucinations:
    plausible, specific, and citing a passage the worker really retrieved. Without it, a hallucination is the
    fixed, obviously false FABRICATED_ANSWER with no sources.
    verify=True adds Chain-of-Verification to the synthesizer: draft, plan fact-check questions, answer them
    independently from the knowledge base (no faults injected there), then revise."""

    def planner(state: GraphState) -> dict:
        plan = llm.structured(prompts.PLANNER_SYSTEM, state["question"], Plan, effort="medium")
        return {"plan": plan}

    def fan_out(state: GraphState) -> list[Send]:
        # One Send per subtask = LangGraph runs those worker calls in parallel
        return [Send("worker", {"subtask": t}) for t in state["plan"].subtasks]

    def attempt_once(subtask, attempt: int) -> WorkerResult:
        fault = faults.pick(run_id, subtask.id, attempt)
        base = {"subtask_id": subtask.id, "question": subtask.question, "attempts": attempt}
        if fault == "crash":
            raise InjectedCrash(f"worker {subtask.id} crashed")
        if fault == "timeout":
            raise InjectedTimeout(f"worker {subtask.id} timed out")
        if fault == "empty":
            return WorkerResult(**base, status="ok", answer="")
        if fault == "hallucinate":
            if fake_answer is None:
                return WorkerResult(**base, status="ok", answer=prompts.FABRICATED_ANSWER, sources=[],
                                    planted_error=prompts.FABRICATED_ANSWER)
            chunks = search(subtask.question)
            text, false_claim = fake_answer(subtask.question, chunks)
            return WorkerResult(**base, status="ok", answer=text, sources=[chunks[0]["url"]] if chunks else [],
                                evidence=chunks, planted_error=false_claim)

        chunks = search(subtask.question)
        answer = llm.structured(prompts.WORKER_SYSTEM, prompts.worker_prompt(subtask.question, chunks),
                                prompts.WorkerAnswer, effort="low", model=WORKER_MODEL)
        return WorkerResult(**base, status="ok", answer=answer.answer, sources=answer.sources, evidence=chunks)

    def worker(inp: WorkerInput) -> dict:
        subtask = inp["subtask"]
        attempts = MAX_ATTEMPTS if policy in ("retry", "validated") else 1
        result = None
        for attempt in range(1, attempts + 1):
            try:
                result = attempt_once(subtask, attempt)
            except (InjectedCrash, InjectedTimeout) as e:
                status = "timeout" if isinstance(e, InjectedTimeout) else "failed"
                result = WorkerResult(subtask_id=subtask.id, question=subtask.question,
                                      status=status, error=str(e), attempts=attempt)
                continue
            if policy == "validated" and (not result.answer.strip() or not result.sources):
                result.status, result.error = "empty", "no answer or no sources"
                continue
            break

        if policy == "fail_fast" and result.status != "ok":
            raise RunAborted(result.error)
        return {"results": [result]}  # reducer appends this to state["results"]

    def synthesizer(state: GraphState) -> dict:
        ok = [r for r in state["results"] if r.status == "ok"]
        missing = [r for r in state["results"] if r.status != "ok"]
        answer = llm.structured(prompts.SYNTH_SYSTEM, prompts.synth_prompt(state["question"], ok, missing),
                                prompts.FinalAnswer, effort="medium")
        if not verify:
            return {"final_answer": answer.answer}

        draft = answer.answer
        plan = llm.structured(prompts.VERIFY_PLAN_SYSTEM, f"Question: {state['question']}\n\nDraft answer:\n{draft}",
                              prompts.VerificationPlan, effort="medium")

        def check(i_q):
            i, q = i_q
            chunks = (verify_search or search)(q)  # fact-checks may read more passages than workers
            a = llm.structured(prompts.WORKER_SYSTEM, prompts.worker_prompt(q, chunks), prompts.WorkerAnswer,
                               effort="low", model=WORKER_MODEL)
            return WorkerResult(subtask_id=100 + i, question=q, status="ok", answer=a.answer, sources=a.sources,
                                evidence=chunks)

        with ThreadPoolExecutor(max_workers=6) as pool:
            checks = list(pool.map(check, enumerate(plan.questions[:6])))
        system = prompts.REVISE_SYSTEM if revise_rule == "strict" else prompts.REVISE_CONTRADICTED_SYSTEM
        revised = llm.structured(system, prompts.revise_prompt(state["question"], draft, checks),
                                 prompts.FinalAnswer, effort="medium")
        return {"final_answer": revised.answer, "draft_answer": draft, "verification": checks}

    def judge(state: GraphState) -> dict:
        # The judge sees the question, aspects, evidence and answer, but not which workers failed.
        prompt = prompts.judge_prompt(state["question"], state.get("aspects", []), state["final_answer"],
                                      prompts.evidence_pool(state["results"] + state.get("verification", [])))
        verdict = llm.structured(prompts.JUDGE_SYSTEM, prompt, Verdict, effort="high")
        return {"verdict": verdict}

    g = StateGraph(GraphState)
    g.add_node("planner", planner)
    g.add_node("worker", worker)
    g.add_node("synthesizer", synthesizer)
    if with_judge:
        g.add_node("judge", judge)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", fan_out, ["worker"])
    g.add_edge("worker", "synthesizer")  # waits for every parallel worker before running
    if with_judge:
        g.add_edge("synthesizer", "judge")
        g.add_edge("judge", END)
    else:  # the experiment judges later, in one discounted batch
        g.add_edge("synthesizer", END)
    return g.compile()
