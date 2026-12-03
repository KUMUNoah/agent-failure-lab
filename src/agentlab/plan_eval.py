"""Compare planner prompts: run every variant on the question set, score each plan, summarize.

    python -m agentlab.plan_eval run --repeats 2            # real API calls (costs money)
    python -m agentlab.plan_eval run --limit 3 --repeats 1  # pilot
    python -m agentlab.plan_eval run --fake                 # offline, free: checks the wiring
    python -m agentlab.plan_eval export-labels              # sample plans for hand-scoring
    python -m agentlab.plan_eval agreement                  # judge vs. hand scores

Two kinds of score per plan:
  - deterministic checks (free, exact): sub-question count in the expected range, duplicates,
    whether out-of-scope conditions kept their own sub-question
  - an LLM judge (Opus 5.5) with a fixed rubric and the hand-written reference aspects
    for each question. The judge never sees which variant wrote the plan (blind).
"""

import argparse
import csv
import json
import random
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from agentlab.llm import MODEL, FakeLLM, LLM, cost_usd
from agentlab.planner_variants import VARIANTS
from agentlab.state import Plan, SubTask

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = ROOT / "evals" / "planner_questions.json"
OUT_DIR = ROOT / "results" / "planner_eval"
SUMMARY_MD = ROOT / "evals" / "planner_eval_results.md"
LABELS_CSV = ROOT / "evals" / "hand_labels.csv"
CRITERIA = ["coverage", "independence", "self_contained", "focus", "granularity"]


class PlanVerdict(BaseModel):
    reasoning: str = Field(description="Brief notes on each criterion, written before the scores")
    coverage: int = Field(ge=1, le=5)
    independence: int = Field(ge=1, le=5)
    self_contained: int = Field(ge=1, le=5)
    focus: int = Field(ge=1, le=5)
    granularity: int = Field(ge=1, le=5)


PLAN_JUDGE_SYSTEM = """You grade research plans. A planner splits a user's question about skin lesions into
sub-questions. Each sub-question goes to a separate worker that searches a knowledge base on six conditions
(actinic keratosis, basal cell carcinoma, melanoma, melanocytic nevus, seborrheic keratosis, squamous cell
carcinoma). Workers see only their own sub-question, never the user's question or other sub-questions.

You get the user's question, reference aspects a complete plan should ask about (written by a person;
a plan may group or word them differently), and the plan. Score each criterion 1-5:

coverage: 5 = every reference aspect is asked by some sub-question. 3 = one aspect missing or only
  partly asked. 1 = most aspects missing. Aspects about conditions outside the six still count:
  dropping them is a coverage miss.
independence: 5 = every sub-question can be answered without another's answer. 3 = one depends on
  another. 1 = the plan only works in sequence.
self_contained: 5 = every sub-question names its condition(s) and makes sense on its own. 3 = one is
  vague or relies on "it"/"this"/the user's situation. 1 = most are unclear without the original question.
focus: 5 = no two sub-questions ask for the same fact and nothing is added that the user didn't ask.
  3 = one redundant or off-topic sub-question. 1 = several.
granularity: 5 = each sub-question is one focused lookup and there are no more than needed.
  3 = one sub-question bundles several unrelated lookups, or the plan splits needlessly fine.
  1 = one sub-question restating the whole multi-part question, or many trivial pieces.

Judge only the plan. Do not answer the question."""


def judge_prompt(q: dict, plan: Plan) -> str:
    aspects = "\n".join(f"- {a}" for a in q["aspects"])
    subs = "\n".join(f"{i}. {t.question}" for i, t in enumerate(plan.subtasks, 1))
    return f"User question: {q['question']}\n\nReference aspects:\n{aspects}\n\nPlan:\n{subs}"


# ---------- deterministic checks ----------

def _norm(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+", s.lower())) - {"the", "a", "an", "of", "is", "what", "how", "does", "do", "and", "in", "to"}


def checks(q: dict, plan: Plan) -> dict:
    subs = [t.question for t in plan.subtasks]
    n = len(subs)
    lo, hi = q["expected"]
    dupes = 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = _norm(subs[i]), _norm(subs[j])
            if a and b and len(a & b) / len(a | b) >= 0.8:
                dupes += 1
    oos_kept = None
    if q["out_of_scope"]:
        text = " ".join(subs).lower()
        oos_kept = all(term in text for term in q["out_of_scope"])
    return {"n_subtasks": n, "count_in_range": lo <= n <= hi, "count_error": max(lo - n, n - hi, 0),
            "near_duplicates": dupes, "out_of_scope_kept": oos_kept}


# ---------- running ----------

def _fake_llm() -> FakeLLM:
    def plan(prompt):
        parts = [p.strip() + "?" for p in prompt.split("?") if p.strip()][:4] or [prompt]
        return Plan(subtasks=[SubTask(id=i, question=p) for i, p in enumerate(parts, 1)])
    verdict = PlanVerdict(reasoning="fake", coverage=4, independence=5, self_contained=4, focus=5, granularity=4)
    return FakeLLM({Plan: plan, PlanVerdict: verdict})


def run_one(llm, variant: str, q: dict, repeat: int) -> dict:
    system, model = VARIANTS[variant]
    rec = {"variant": variant, "model": model, "qid": q["id"], "qtype": q["type"], "repeat": repeat,
           "question": q["question"]}
    try:
        t0 = time.perf_counter()
        plan, u_plan = llm.structured(system, q["question"], Plan, effort="medium", model=model, return_usage=True)
        rec["plan_seconds"] = round(time.perf_counter() - t0, 2)
        rec["plan"] = [t.question for t in plan.subtasks]
        rec["plan_cost"] = cost_usd(u_plan)
        rec["plan_output_tokens"] = u_plan["output_tokens"]
        rec.update(checks(q, plan))
        verdict, u_judge = llm.structured(PLAN_JUDGE_SYSTEM, judge_prompt(q, plan), PlanVerdict,
                                          effort="high", model=MODEL, return_usage=True)
        rec["judge"] = verdict.model_dump()
        rec["judge_cost"] = cost_usd(u_judge)
        rec["score"] = statistics.mean(rec["judge"][c] for c in CRITERIA)
    except anthropic.AuthenticationError:
        raise  # a bad key fails every call; stop instead of logging 300 errors
    except Exception as e:  # one bad call shouldn't kill a 300-call run; it's reported in the summary
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def summarize(records: list[dict]) -> str:
    lines = ["| Variant | Model | Judge score (1-5) | " + " | ".join(CRITERIA) +
             " | Count in range | Out-of-scope kept | Avg sub-questions | $ / plan | s / plan | Errors |",
             "|" + "---|" * (len(CRITERIA) + 9)]
    for v in VARIANTS:
        rs = [r for r in records if r["variant"] == v]
        ok = [r for r in rs if "error" not in r]
        if not rs:
            continue
        if not ok:
            lines.append(f"| {v} | | all {len(rs)} failed |")
            continue
        m = lambda xs: statistics.mean(xs) if xs else float("nan")
        oos = [r["out_of_scope_kept"] for r in ok if r["out_of_scope_kept"] is not None]
        lines.append(
            f"| {v} | {ok[0]['model'].replace('claude-', '')} | **{m([r['score'] for r in ok]):.2f}** | "
            + " | ".join(f"{m([r['judge'][c] for r in ok]):.2f}" for c in CRITERIA)
            + f" | {m([r['count_in_range'] for r in ok]):.0%} | {(f"{m(oos):.0%}" if oos else "-")} | {m([r['n_subtasks'] for r in ok]):.1f}"
            f" | {m([r['plan_cost'] for r in ok]):.4f} | {m([r['plan_seconds'] for r in ok]):.1f} | {len(rs) - len(ok)} |")
    # score by question type: where does each prompt win or lose?
    types = sorted({r["qtype"] for r in records})
    lines += ["", "Judge score by question type:", "",
              "| Variant | " + " | ".join(types) + " |", "|" + "---|" * (len(types) + 1)]
    for v in VARIANTS:
        ok = [r for r in records if r["variant"] == v and "error" not in r]
        if ok:
            cells = []
            for t in types:
                xs = [r["score"] for r in ok if r["qtype"] == t]
                cells.append(f"{statistics.mean(xs):.2f}" if xs else "-")
            lines.append(f"| {v} | " + " | ".join(cells) + " |")
    total = sum(r.get("plan_cost", 0) + r.get("judge_cost", 0) for r in records)
    lines += ["", f"{len(records)} plans, total API cost ${total:.2f}"]
    return "\n".join(lines)


def cmd_run(args):
    questions = json.loads(QUESTIONS.read_text())[: args.limit or None]
    variants = args.variants.split(",") if args.variants else list(VARIANTS)
    llm = _fake_llm() if args.fake else LLM()
    jobs = [(v, q, r) for r in range(args.repeats) for q in questions for v in variants]
    print(f"[plan_eval] {len(jobs)} plans ({len(variants)} variants x {len(questions)} questions x {args.repeats} repeats)")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(lambda j: run_one(llm, *j), jobs))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = "fake" if args.fake else datetime.now().strftime("%Y%m%d-%H%M%S")
    raw = OUT_DIR / f"{tag}.json"
    raw.write_text(json.dumps(records, indent=1))
    summary = summarize(records)
    print(summary)
    print(f"[plan_eval] raw records: {raw}")
    if not args.fake and not args.limit:
        SUMMARY_MD.write_text(f"# Planner prompt eval ({tag})\n\n{summary}\n")
        print(f"[plan_eval] summary: {SUMMARY_MD}")


def _latest() -> Path:
    runs = sorted(p for p in OUT_DIR.glob("*.json") if p.stem != "fake")
    if not runs:
        raise SystemExit("no real run in results/planner_eval yet")
    return runs[-1]


def cmd_export_labels(args):
    """Write a blind sample of plans for a person to score with the same rubric."""
    records = [r for r in json.loads(_latest().read_text()) if "error" not in r]
    sample = random.Random(0).sample(records, min(args.n, len(records)))
    with LABELS_CSV.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "question", "plan"] + CRITERIA)
        for i, r in enumerate(sample):
            w.writerow([i, r["question"], "\n".join(f"{k}. {s}" for k, s in enumerate(r["plan"], 1))] + [""] * len(CRITERIA))
    (LABELS_CSV.with_suffix(".key.json")).write_text(json.dumps(sample, indent=1))
    print(f"[plan_eval] fill in the score columns of {LABELS_CSV} (rubric: PLAN_JUDGE_SYSTEM in plan_eval.py)")


def cmd_agreement(args):
    """How often does the judge agree with the hand scores? (exact and within 1 point)"""
    key = json.loads(LABELS_CSV.with_suffix(".key.json").read_text())
    rows = list(csv.DictReader(LABELS_CSV.open()))
    exact = within1 = n = 0
    diffs = []
    for row in rows:
        rec = key[int(row["row"])]
        for c in CRITERIA:
            if not row[c].strip():
                continue
            h, j = int(row[c]), rec["judge"][c]
            n += 1
            exact += h == j
            within1 += abs(h - j) <= 1
            diffs.append(j - h)
    if not n:
        raise SystemExit("no hand scores filled in yet")
    print(f"[plan_eval] {n} scores: exact agreement {exact / n:.0%}, within 1 point {within1 / n:.0%}, "
          f"judge minus human on average {statistics.mean(diffs):+.2f}")


def main():
    load_dotenv(ROOT / ".env")  # ANTHROPIC_API_KEY lives in agent-failure-lab/.env (gitignored)
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--repeats", type=int, default=2)
    r.add_argument("--limit", type=int, default=0, help="only the first N questions (pilot)")
    r.add_argument("--variants", default="", help="comma-separated subset")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--fake", action="store_true", help="offline FakeLLM, no cost")
    e = sub.add_parser("export-labels")
    e.add_argument("--n", type=int, default=20)
    sub.add_parser("agreement")
    args = p.parse_args()
    {"run": cmd_run, "export-labels": cmd_export_labels, "agreement": cmd_agreement}[args.cmd](args)


if __name__ == "__main__":
    main()
