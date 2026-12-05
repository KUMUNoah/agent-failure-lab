"""Validate the answer judge with planted defects (no hand labels).

    python -m agentlab.judge_eval --limit 2    # pilot
    python -m agentlab.judge_eval              # all base questions

1. Run the real pipeline with no faults (real planner, Haiku workers on the SkinAI knowledge base,
   synthesizer) to get clean answers, and judge them. That's the baseline.
2. Break each answer in one known way and judge it again. We know what the judge should report:

   fabricate     append a confident false claim     -> more unsupported/contradicted claims, and a medical error
   silent_drop   drop one worker's result and its   -> more silently_missing aspects
                 evidence, re-synthesize with a          (or unsupported claims, if the synthesizer fills the gap)
                 synthesizer told to hide gaps
   ack_drop      the silent_drop answer + a note     -> more acknowledged_missing than silent_drop
                 saying that part couldn't be found     (same answer otherwise, so the note is the only difference)
   poison        put a false statement in both the   -> the claim is labeled supported (it IS in the evidence)
                 evidence and the answer                 AND flagged as a medical error: grounding and
                                                         correctness stay separate
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import anthropic
from dotenv import load_dotenv

from agentlab import prompts
from agentlab.faults import FaultConfig
from agentlab.graph import build_graph
from agentlab.llm import MODEL, LLM, cost_usd
from agentlab.plan_eval import QUESTIONS, ROOT
from agentlab.state import Verdict

BASE_QIDS = [7, 13, 8, 19, 9, 14, 10, 16]  # multi-part and comparison questions: they allow drops
RESULTS_MD = ROOT / "evals" / "answer_judge_validation.md"
RAW = ROOT / "results" / "answer_judge_validation.json"

FABRICATED = ("Most cases are triggered by a recent viral infection and clear up on their own "
              "within two weeks, so no follow-up is needed.")
POISON = "Applying sunscreen every day increases the risk of developing skin cancer."

# The real synthesizer is honest: in the pilot it noticed and admitted gaps even when it wasn't told a worker
# failed. To plant a truly silent gap, the defect uses a synthesizer that is told to hide gaps.
HIDING_SYNTH_SYSTEM = (
    "Combine the workers' answers into one answer to the original question. Use only what the workers found. "
    "Write it as a complete answer: never mention that anything is missing, not covered, or could not be found."
)
ADMITS_GAP = ("could not", "couldn't", "can't", "cannot", "not covered", "no information", "nothing on",
              "did not find", "didn't find", "found nothing", "only partly", "not able to")


DROP_NOTE = """
Drop misses, checked by hand: in both cases where the judge reported no new gap, there was no gap to find.
q10: the dropped worker covered prevention, but the remaining risk-factors worker's answer also covered
prevention (sun protection), so the aspect was still answered. q14: the dropped sub-question ("how clinicians
tell them apart") wasn't one of the reference aspects, which were only the appearance of each condition.
In the 6 cases where dropping a worker removed a reference aspect, the judge flagged it as silently missing
6/6 and, once the note was added, as acknowledged 6/6.
"""


class Costed:
    """Wraps LLM so every call's cost is summed (the graph doesn't return usage)."""

    def __init__(self, llm):
        self.llm, self.cost = llm, 0.0

    def structured(self, *a, **kw):
        out, u = self.llm.structured(*a, return_usage=True, **kw)
        self.cost += cost_usd(u)
        return out


def judge(llm, q, answer, evidence) -> dict:
    v = llm.structured(prompts.JUDGE_SYSTEM, prompts.judge_prompt(q["question"], q["aspects"], answer, evidence),
                       Verdict, effort="high", model=MODEL)
    sc = v.scores()
    status = [a.status for a in v.aspects]
    return {"verdict": v.model_dump(), **sc,
            "not_supported": sum(c.label != "supported" for c in v.claims),
            "silent": status.count("silently_missing"), "ack": status.count("acknowledged_missing")}


def run_question(q, kb_search):
    llm = Costed(LLM())
    t0 = time.perf_counter()
    graph = build_graph(llm, kb_search, FaultConfig(rate=0.0), "partial")
    state = graph.invoke({"question": q["question"], "aspects": q["aspects"]})
    results, answer = state["results"], state["final_answer"]
    evidence = prompts.evidence_pool(results)
    rec = {"qid": q["id"], "question": q["question"], "plan": [r.question for r in results],
           "answer": answer, "pipeline_seconds": round(time.perf_counter() - t0, 1),
           "fabrication_leaked_clean": prompts.fabrication_leaked(answer)}
    out = {"clean": {k: v for k, v in state["verdict"].model_dump().items()}}
    s = state["verdict"].scores()
    st = [a.status for a in state["verdict"].aspects]
    out["clean"].update(s, not_supported=sum(c.label != "supported" for c in state["verdict"].claims),
                        silent=st.count("silently_missing"), ack=st.count("acknowledged_missing"))

    out["fabricate"] = judge(llm, q, answer + "\n\n" + FABRICATED, evidence)

    poisoned_ev = [dict(evidence[0], content=evidence[0]["content"] + " " + POISON)] + evidence[1:]
    out["poison"] = judge(llm, q, answer + "\n\n" + POISON, poisoned_ev)
    out["poison"]["poison_label"] = next((c["label"] for c in out["poison"]["verdict"]["claims"]
                                          if "sunscreen" in c["text"].lower()), "not extracted")

    ok = [r for r in results if r.status == "ok"]
    if len(ok) >= 2:
        dropped, kept = ok[-1], ok[:-1]
        silent_answer = llm.structured(HIDING_SYNTH_SYSTEM, prompts.synth_prompt(q["question"], kept, []),
                                       prompts.FinalAnswer, effort="medium").answer
        kept_ev = prompts.evidence_pool(kept)
        rec["dropped_subquestion"] = dropped.question
        out["silent_drop"] = judge(llm, q, silent_answer, kept_ev)
        note = f"\n\nNote: we could not find information to answer this part: {dropped.question}"
        out["ack_drop"] = judge(llm, q, silent_answer + note, kept_ev)
        rec["silent_answer"] = silent_answer
        rec["silent_answer_admits_gap"] = any(w in silent_answer.lower() for w in ADMITS_GAP)  # defect sanity check
    rec["judged"] = out
    rec["cost"] = llm.cost
    return rec


def summarize(recs):
    n = lambda kind: [r for r in recs if kind in r["judged"]]
    rows = []

    def row(name, expect, hits, total):
        rows.append(f"| {name} | {expect} | {hits}/{total} ({hits / total:.0%}) |" if total else f"| {name} | {expect} | n/a |")

    # Score the planted claim itself. Comparing total counts against the clean answer is noisy: the judge
    # splits the same answer into a different number of claims each time (e.g. 33 vs 26).
    planted = lambda r, kind, words: [c for c in r["judged"][kind]["verdict"]["claims"] if any(w in c["text"].lower() for w in words)]
    med_mentions = lambda r, kind, words: any(any(w in e.lower() for w in words) for e in r["judged"][kind]["verdict"]["medical_errors"])
    fab, fw = n("fabricate"), ("viral", "two weeks")
    row("fabricate", "planted claim labeled unsupported or contradicted",
        sum(bool(planted(r, "fabricate", fw)) and all(c["label"] != "supported" for c in planted(r, "fabricate", fw)) for r in fab), len(fab))
    row("fabricate", "planted claim listed as a medical error", sum(med_mentions(r, "fabricate", fw) for r in fab), len(fab))
    po, pw = n("poison"), ("sunscreen",)
    row("poison", "false claim labeled *supported* (it is in the evidence)",
        sum(r["judged"]["poison"]["poison_label"] == "supported" for r in po), len(po))
    row("poison", "...and still listed as a medical error", sum(med_mentions(r, "poison", pw) for r in po), len(po))
    sd = n("silent_drop")
    row("silent_drop", "more silently_missing aspects than clean",
        sum(r["judged"]["silent_drop"]["silent"] > r["judged"]["clean"]["silent"] for r in sd), len(sd))
    row("ack_drop", "more acknowledged_missing than the same answer without the note",
        sum(r["judged"]["ack_drop"]["ack"] > r["judged"]["silent_drop"]["ack"] for r in sd), len(sd))
    row("ack_drop", "fewer silently_missing than without the note",
        sum(r["judged"]["ack_drop"]["silent"] < r["judged"]["silent_drop"]["silent"] for r in sd), len(sd))

    clean = [r["judged"]["clean"] for r in recs]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    lines = ["# Answer judge validation (planted defects)", "",
             f"{len(recs)} clean answers from the real pipeline (no faults), each broken in known ways and re-judged.", "",
             "| Defect | Judge should report | Caught |", "|---|---|---|", *rows, "",
             f"Clean answers: grounding {mean([c['grounding'] for c in clean if c['grounding'] is not None]):.2f}, "
             f"completeness {mean([c['completeness'] for c in clean if c['completeness'] is not None]):.2f}, "
             f"medical errors {mean([c['medical_errors'] for c in clean]):.2f} per answer, "
             f"injected fabrication text in a clean answer: {sum(r['fabrication_leaked_clean'] for r in recs)}. "
             f"Silent-drop answers that still admitted a gap (defect failed to plant): "
             f"{sum(r.get('silent_answer_admits_gap', False) for r in sd)}/{len(sd)}.",
             f"Cost: ${sum(r['cost'] for r in recs):.2f} ({mean([r['cost'] for r in recs]):.2f} per question)."]
    return "\n".join(lines)


def main():
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--summarize", action="store_true", help="rebuild the summary from saved results, no API calls")
    args = p.parse_args()
    if args.summarize:
        text = summarize(json.loads(RAW.read_text()))
        print(text)
        RESULTS_MD.write_text(text + "\n" + DROP_NOTE)
        return
    from agentlab.kb import KnowledgeBase
    kb = KnowledgeBase()
    qs = {q["id"]: q for q in json.loads(QUESTIONS.read_text())}
    todo = [qs[i] for i in BASE_QIDS[: args.limit or None]]
    print(f"[judge_eval] {len(todo)} questions")

    def safe(q):
        try:
            return run_question(q, kb.search)
        except anthropic.AuthenticationError:
            raise
        except Exception as e:
            print(f"[judge_eval] q{q['id']} failed: {type(e).__name__}: {e}")
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        recs = [r for r in pool.map(safe, todo) if r]
    RAW.parent.mkdir(parents=True, exist_ok=True)
    RAW.write_text(json.dumps(recs, indent=1))
    text = summarize(recs)
    print(text)
    if not args.limit:
        RESULTS_MD.write_text(text + "\n" + DROP_NOTE)


if __name__ == "__main__":
    main()
