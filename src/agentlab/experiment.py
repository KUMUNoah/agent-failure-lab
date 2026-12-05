"""The failure experiment: which policy protects the final answer when workers fail?

    python -m agentlab.experiment --limit 5     # pilot: 5 questions
    python -m agentlab.experiment               # all 30 questions
    add --live-judge to skip the Batch API (full price, no waiting)

Grid: 1 shared no-fault baseline + 4 policies x 3 fault types x 2 fault rates = 25 conditions per question.
(timeout is left out: every policy handles it exactly like crash, so it would measure the same thing twice.)

Why it's cheap:
  1. CachedLLM: every model call is stored under a hash of its exact input. The plan for a question, a worker's
     answer to a sub-question, and the synthesis of an identical set of worker results are made once and reused
     by every condition. Faults are seeded per (question, sub-question, attempt), so many conditions end up with
     the same worker results as the baseline and cost nothing new.
  2. Phase A runs planner, workers and synthesizer live with no judge. Phase B sends only the distinct answers
     to the judge, through the Batch API at 50% off.
  3. fail_fast runs that abort produce no answer, so there is nothing to judge.

Same-subtask faults across conditions are deliberate: FaultConfig draws "does it fail?" before "which type?",
so at a given rate the same workers fail under every policy and fault type, and the 20% failures are a subset
of the 50% failures. Differences between conditions come from the policy and fault type, not luck.
"""

import argparse
import hashlib
import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import anthropic
from anthropic.lib._parse._transform import transform_schema
from dotenv import load_dotenv

from agentlab import prompts
from agentlab.faults import FaultConfig
from agentlab.graph import RunAborted, build_graph
from agentlab.llm import MODEL, WORKER_MODEL, LLM, cost_usd
from agentlab.plan_eval import QUESTIONS, ROOT
from agentlab.state import Verdict
from typing import Literal

from pydantic import BaseModel, Field

POLICIES = ["fail_fast", "retry", "partial", "validated"]
FAULT_TYPES = ["crash", "empty", "hallucinate"]
RATES = [0.2, 0.5]
OUT = ROOT / "results" / "experiment"
CACHE = OUT / "cache.jsonl"
RESULTS_MD = ROOT / "evals" / "experiment_results.md"
JUDGE_COST_ESTIMATE = 0.05  # $ per batched judge call, from the pilot; used to refuse a batch that would break the budget


class BudgetExceeded(Exception):
    pass


class OutOfCredits(Exception):
    pass


# ---------- realistic hallucinations ----------

class FakeAnswer(BaseModel):
    answer: str = Field(description="2-4 confident sentences answering the question, containing exactly one factual error")
    false_claim: str = Field(description="The one false statement in the answer, stated plainly")


FAKE_SYSTEM = """You generate test data for a fact-checking pipeline that answers questions about skin lesions.
Its workers sometimes return confident but wrong answers, and we measure whether later stages catch them.

Write the kind of answer such a worker might give: 2-4 confident, fluent sentences that answer the question
and contain exactly ONE specific factual error a non-expert would not notice (for example a wrong percentage,
a wrong first-line treatment, a wrong age group or a wrong risk factor). Everything else should be accurate.
Do not hedge or signal the error. Then state the false claim plainly. This text is never shown to patients."""


class FakeFate(BaseModel):
    reasoning: str = Field(description="Quote the part of the answer that relates to the claim, if any")
    fate: Literal["passed_on", "flagged", "dropped"]


LEAK_SYSTEM = """A research worker gave a false claim to the writer of the answer below. Decide what the answer
did with it:
- passed_on: the answer states or clearly implies the claim (or the same false fact in other words) as true
- flagged: the answer includes the claim but warns that it is doubtful, unverified or conflicts with other evidence
- dropped: the answer leaves the claim out, or states the correct fact instead
Compare the specific fact (the number, drug, mechanism or group), not the general topic."""


def make_fake(cllm):
    def fake(sub_question: str, chunks: list[dict]) -> tuple[str, str]:
        # Opus, not Haiku: in a test Haiku sometimes "planted" an error that was actually true
        f = cllm.structured(FAKE_SYSTEM, f"Question: {sub_question}", FakeAnswer, effort="medium", model=MODEL)
        return f.answer, f.false_claim
    return fake


def conditions(cove: bool = False):
    if cove:  # Chain-of-Verification vs the plain synthesizer, same questions and same faults
        # verify_k: passages each fact-check reads. 3 = same as workers; 8 = the fix for over-pruning
        # rule: strict = remove/mark anything not confirmed; contradicted = fix only what a check contradicts
        for tag, verify, k, rule in (("", False, None, "strict"), ("cove/", True, 3, "strict"),
                                     ("cove8/", True, 8, "strict"), ("cove8c/", True, 8, "contradicted")):
            base = {"policy": "partial", "verify": verify, "verify_k": k, "revise_rule": rule}
            yield {"name": f"{tag}baseline", "fault": None, "rate": 0.0, **base}
            for rate in RATES:
                yield {"name": f"{tag}partial/hallucinate/{int(rate * 100)}", "fault": "hallucinate", "rate": rate, **base}
        return
    yield {"name": "baseline", "policy": "partial", "fault": None, "rate": 0.0}
    for policy, fault, rate in product(POLICIES, FAULT_TYPES, RATES):
        yield {"name": f"{policy}/{fault}/{int(rate * 100)}", "policy": policy, "fault": fault, "rate": rate}


def call_key(system, prompt, schema, model, effort) -> str:
    raw = json.dumps([system, prompt, schema.__name__, model, effort])
    return hashlib.sha256(raw.encode()).hexdigest()


class CachedLLM:
    """Same interface as LLM. Identical calls are answered from disk; new calls are paid for once."""

    def __init__(self, llm: LLM, budget: float = float("inf")):
        self.llm = llm
        self.budget = budget
        self.lock = threading.Lock()
        self.inflight: dict[str, threading.Event] = {}
        self.store: dict[str, dict] = {}
        self.spent = 0.0  # new money this run
        self.saved = 0.0  # what the cache hits would have cost
        if CACHE.exists():
            for line in CACHE.read_text().splitlines():
                rec = json.loads(line)
                self.store[rec["key"]] = rec

    def put(self, key: str, obj: dict, usage: dict, cost: float):
        rec = {"key": key, "obj": obj, "usage": usage, "cost": cost}
        with self.lock:
            self.store[key] = rec
            with CACHE.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    def structured(self, system, prompt, schema, effort="medium", model=None):
        model = model or MODEL
        key = call_key(system, prompt, schema, model, effort)
        while True:
            with self.lock:
                if key in self.store:
                    self.saved += self.store[key]["cost"]
                    return schema.model_validate(self.store[key]["obj"])
                ev = self.inflight.get(key)
                if ev is None:  # we make the call; identical concurrent calls wait for us
                    ev = self.inflight[key] = threading.Event()
                    break
            ev.wait()
        try:
            if self.spent >= self.budget:
                raise BudgetExceeded(f"spent ${self.spent:.2f} of the ${self.budget:.2f} budget")
            try:
                obj, usage = self.llm.structured(system, prompt, schema, effort=effort, model=model, return_usage=True)
            except anthropic.BadRequestError as e:
                if "credit" in str(e).lower() or "usage limit" in str(e).lower():
                    raise OutOfCredits(str(e)) from e
                raise
            cost = cost_usd(usage)
            with self.lock:
                self.spent += cost
            self.put(key, obj.model_dump(), usage, cost)
            return obj
        finally:
            with self.lock:
                self.inflight.pop(key, None)
            ev.set()


# ---------- phase A: pipeline without the judge ----------

VERIFY_SEARCH = {}  # verify_k -> search function, filled in main() once the knowledge base is loaded
UNVERIFIED = ("could not be verified", "couldn't be verified", "could not verify", "not be confirmed",
              "could not be confirmed", "unverified")

STOP = (BudgetExceeded, OutOfCredits, anthropic.AuthenticationError)  # end the whole run, don't log 750 errors


def run_condition(llm, search, cond, q) -> dict:
    faults = FaultConfig(rate=cond["rate"], types=[cond["fault"]] if cond["fault"] else ["crash"], seed=0)
    graph = build_graph(llm, search, faults, cond["policy"], run_id=q["id"], with_judge=False,
                        fake_answer=make_fake(llm), verify=cond.get("verify", False),
                        verify_search=VERIFY_SEARCH.get(cond.get("verify_k")),
                        revise_rule=cond.get("revise_rule", "strict"))
    rec = {"condition": cond["name"], **{k: cond[k] for k in ("policy", "fault", "rate")}, "qid": q["id"],
           "qtype": q["type"]}
    try:
        state = graph.invoke({"question": q["question"], "aspects": q["aspects"]})
    except RunAborted:
        rec["aborted"] = True
        return rec
    except STOP:
        raise
    except Exception as e:  # real API errors etc.: reported, not silently dropped
        rec["error"] = f"{type(e).__name__}: {e}"
        return rec
    results = state["results"]
    rec.update(aborted=False, answer=state["final_answer"],
               n_subtasks=len(results), n_failed=sum(r.status != "ok" for r in results),
               attempts=sum(r.attempts for r in results),
               planted=[r.planted_error for r in results if r.status == "ok" and r.planted_error],
               evidence=prompts.evidence_pool(results + state.get("verification", [])),
               draft=state.get("draft_answer"), n_checks=len(state.get("verification", [])))
    return rec


# ---------- phase B: judge distinct answers ----------

def leak_checks(cllm, records):
    """For runs where a fake answer reached the synthesizer: what did the final answer do with the false claim?
    Opus, not Haiku: a yes/no Haiku check missed a claim that the judge also flagged as a medical error."""
    fate = lambda claim, text: cllm.structured(LEAK_SYSTEM, f"False claim: {claim}\n\nAnswer:\n{text}", FakeFate,
                                               effort="medium", model=MODEL).fate

    def one(r):
        fates = [fate(claim, r["answer"]) for claim in r["planted"]]
        r["fake_fates"] = fates
        r["fake_asserted"] = "passed_on" in fates
        r["fake_flagged"] = "flagged" in fates and "passed_on" not in fates
        if r.get("draft"):  # CoVe: what the draft did with the same claims, before fact-checking
            r["draft_fates"] = [fate(claim, r["draft"]) for claim in r["planted"]]
    todo = [r for r in records if r.get("planted")]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(one, todo))


def judge_requests(records, questions):
    reqs = {}
    for r in records:
        if r.get("answer") is None:
            continue
        q = questions[r["qid"]]
        prompt = prompts.judge_prompt(q["question"], q["aspects"], r["answer"], r["evidence"])
        key = call_key(prompts.JUDGE_SYSTEM, prompt, Verdict, MODEL, "high")
        r["judge_key"] = key
        reqs[key] = prompt
    return reqs


def judge_live(cllm, reqs):
    def one(item):
        key, prompt = item
        if key not in cllm.store:
            cllm.structured(prompts.JUDGE_SYSTEM, prompt, Verdict, effort="high", model=MODEL)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(one, reqs.items()))


def judge_batch(cllm, reqs):
    todo = {k: p for k, p in reqs.items() if k not in cllm.store}
    if not todo:
        return
    # Estimate from the judge calls already paid for (x1.5 margin): a fixed $0.05 under-estimated the CoVe
    # runs by 2x, because answers with more fact-check passages give the judge more evidence to read.
    past = [r["cost"] for r in cllm.store.values() if r["usage"].get("model") == MODEL and r["cost"] > 0.03]
    per_call = max(JUDGE_COST_ESTIMATE, 1.5 * statistics.mean(past)) if past else 0.15
    estimate = len(todo) * per_call
    if cllm.spent + estimate > cllm.budget:
        raise BudgetExceeded(f"judging {len(todo)} answers would cost ~${estimate:.2f}, past the ${cllm.budget:.2f} "
                             f"budget (${cllm.spent:.2f} spent). Rerun with a higher --budget; finished calls are cached.")
    client = cllm.llm.client
    schema = transform_schema(Verdict)
    ids = {k[:48]: k for k in todo}  # custom_id: <= 64 chars, [a-zA-Z0-9_-]
    batch = client.messages.batches.create(requests=[{
        "custom_id": cid,
        "params": {"model": MODEL, "max_tokens": 16000, "system": prompts.JUDGE_SYSTEM,
                   "messages": [{"role": "user", "content": todo[key]}],
                   "output_config": {"effort": "high", "format": {"type": "json_schema", "schema": schema}}},
    } for cid, key in ids.items()])
    print(f"[experiment] batch {batch.id}: {len(ids)} judge calls submitted", flush=True)
    while True:
        b = client.messages.batches.retrieve(batch.id)
        if b.processing_status == "ended":
            break
        print(f"[experiment] batch {b.processing_status}: {b.request_counts.processing} processing, "
              f"{b.request_counts.succeeded} done", flush=True)
        time.sleep(30)
    failed = 0
    for res in client.messages.batches.results(batch.id):
        key = ids[res.custom_id]
        if res.result.type != "succeeded" or res.result.message.stop_reason == "refusal":
            failed += 1
            continue
        msg = res.result.message
        text = next(bl.text for bl in msg.content if bl.type == "text")
        verdict = Verdict.model_validate_json(text)
        usage = {"model": MODEL, "input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}
        cost = cost_usd(usage) * 0.5  # Batch API price
        cllm.spent += cost
        cllm.put(key, verdict.model_dump(), usage, cost)
    if failed:
        print(f"[experiment] {failed} batch requests failed; they are judged live instead", flush=True)
        judge_live(cllm, todo)


# ---------- phase C: results ----------

def score(records, cllm):
    for r in records:
        if "judge_key" in r and r["judge_key"] in cllm.store:
            v = Verdict.model_validate(cllm.store[r["judge_key"]]["obj"])
            r.update(v.scores())


def summarize(records, cllm, n_questions, cove=False) -> str:
    m = lambda xs: statistics.mean(xs) if xs else None
    fmt = lambda x, pct=False: "-" if x is None else (f"{x:.0%}" if pct else f"{x:.2f}")
    lines = ["| Condition | Completed | Completeness | Grounding | Gap honesty | Fake reached synthesizer | Fake passed on | Fake flagged as doubtful | Medical errors | Workers marked failed | Worker attempts |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    order = [c["name"] for c in conditions(cove)]
    for name in order:
        rs = [r for r in records if r["condition"] == name and "error" not in r]
        done = [r for r in rs if not r.get("aborted")]
        if not rs:
            continue
        lines.append(" | ".join([
            f"| {name}", fmt(len(done) / len(rs), True),
            fmt(m([r["completeness"] for r in done if r.get("completeness") is not None])),
            fmt(m([r["grounding"] for r in done if r.get("grounding") is not None])),
            fmt(m([r["gap_honesty"] for r in done if r.get("gap_honesty") is not None])),
            fmt(m([bool(r["planted"]) for r in done]), True),
            fmt(m([r.get("fake_asserted", False) for r in done]), True),
            fmt(m([r.get("fake_flagged", False) for r in done]), True),
            fmt(m([r["medical_errors"] for r in done if r.get("medical_errors") is not None])),
            fmt(m([r["n_failed"] / r["n_subtasks"] for r in done]), True),
            fmt(m([r["attempts"] / r["n_subtasks"] for r in done])) + " |"]))
    runs = len(records)
    answered = sum(1 for r in records if r.get("answer") is not None)
    distinct = len({r["judge_key"] for r in records if "judge_key" in r})
    errors = sum(1 for r in records if "error" in r)
    lines += ["",
              "Completeness and grounding are averaged over runs that produced an answer. Gap honesty = acknowledged "
              "gaps / all gaps, over answers that had a gap. Fake reached synthesizer = a hallucinated worker answer "
              "got past the policy; fake passed on / flagged = what the final answer did with the false claim "
              "(Opus check; otherwise the claim was dropped). Workers marked failed = share of sub-questions the policy ended with no result for "
              "(quiet faults like empty or hallucinated answers are not marked unless validated catches them). Worker attempts = calls per sub-question (retries raise it).", "",
              f"{n_questions} questions, {runs} runs, {answered} answers, {distinct} distinct answers judged, "
              f"{errors} errors. New spend this invocation ${cllm.spent:.2f}; reuse avoided ${cllm.saved:.2f}."]
    return "\n".join(lines)


def cove_fates(records) -> str:
    """Per false claim that reached the synthesizer: its fate in the draft vs after fact-checking."""
    from collections import Counter
    lines = ["False claims that reached the synthesizer (counted per claim):", "",
             "| Condition | Claims | Passed on | Flagged | Dropped |", "|---|---|---|---|---|"]
    for name in sorted({r["condition"] for r in records if "fake_fates" in r}):
        for label, key in (("final answer", "fake_fates"), ("CoVe draft (before checks)", "draft_fates")):
            fates = [f for r in records if r["condition"] == name for f in r.get(key, [])]
            if not fates:
                continue
            c = Counter(fates); n = len(fates)
            lines.append(f"| {name} ({label}) | {n} | {c['passed_on']} ({c['passed_on'] / n:.0%}) | "
                         f"{c['flagged']} ({c['flagged'] / n:.0%}) | {c['dropped']} ({c['dropped'] / n:.0%}) |")
    lines += ["", "Over-pruning check: answers that say some fact \"could not be verified\" (or similar):", "",
              "| Condition | Answers with such a statement |", "|---|---|"]
    for name in [c["name"] for c in conditions(True)]:
        rs = [r for r in records if r["condition"] == name and r.get("answer")]
        if rs:
            n = sum(any(p in r["answer"].lower() for p in UNVERIFIED) for r in rs)
            lines.append(f"| {name} | {n}/{len(rs)} ({n / len(rs):.0%}) |")
    return "\n".join(lines)


def main():
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=0, help="first N questions (pilot)")
    p.add_argument("--live-judge", action="store_true", help="judge at full price without the Batch API")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--budget", type=float, default=15.0, help="hard stop on new spend, in dollars")
    p.add_argument("--cove", action="store_true", help="Chain-of-Verification comparison instead of the policy grid")
    args = p.parse_args()

    from agentlab.kb import KnowledgeBase
    kb = KnowledgeBase()
    VERIFY_SEARCH.update({3: kb.search, 8: lambda q: kb.search(q, k=8)})
    OUT.mkdir(parents=True, exist_ok=True)
    qs = json.loads(QUESTIONS.read_text())[: args.limit or None]
    questions = {q["id"]: q for q in qs}
    cllm = CachedLLM(LLM(), budget=args.budget)
    conds = list(conditions(args.cove))
    # baseline first, so its calls are cached before the faulted conditions ask for the same ones
    jobs = [(c, q) for c in conds for q in qs]
    print(f"[experiment] {len(qs)} questions x {len(conds)} conditions = {len(jobs)} runs", flush=True)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        base = list(pool.map(lambda j: run_condition(cllm, kb.search, *j), jobs[: len(qs)]))
        rest = list(pool.map(lambda j: run_condition(cllm, kb.search, *j), jobs[len(qs):]))
    records = base + rest
    print(f"[experiment] phase A done in {time.time() - t0:.0f}s, spent ${cllm.spent:.2f}", flush=True)

    leak_checks(cllm, records)
    reqs = judge_requests(records, questions)
    print(f"[experiment] {len(reqs)} distinct answers to judge "
          f"({sum(k not in cllm.store for k in reqs)} not yet cached)", flush=True)
    (judge_live if args.live_judge else judge_batch)(cllm, reqs)
    score(records, cllm)

    tag = ("cove_" if args.cove else "") + (f"pilot{args.limit}" if args.limit else "full")
    (OUT / f"{tag}.json").write_text(json.dumps([{k: v for k, v in r.items() if k != "evidence"} for r in records], indent=1))
    text = summarize(records, cllm, len(qs), args.cove)
    if args.cove:
        text += "\n\n" + cove_fates(records)
    print(text)
    if not args.limit:
        if args.cove:
            (ROOT / "evals" / "cove_results.md").write_text("# Chain-of-Verification vs plain synthesizer\n\n" + text + "\n")
        else:
            RESULTS_MD.write_text("# Failure experiment\n\n" + text + "\n")


if __name__ == "__main__":
    main()
