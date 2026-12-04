"""Check the plan judge without hand labels, and compare prompts head-to-head.

    python -m agentlab.meta_eval defects      # planted defects: does the judge catch known flaws?
    python -m agentlab.meta_eval pairwise     # head-to-head: rules vs every other prompt, both orders
    add --fake to either for a free offline wiring check

1. Planted defects. Take plans the judge scored 5/5 on every criterion, break each in one known way,
   and re-judge. We made the defect, so we know which criterion should drop:
       drop_subtask -> coverage        duplicate  -> focus          pronoun -> self_contained
       merge        -> granularity     dependency -> independence
   Clean copies are re-judged too: if their scores drop, that's a false alarm.

2. Pairwise. Absolute 1-5 scores bunched near 5, so they barely separate prompts. Asking "which of
   these two plans is better?" is a finer test. Every pair is judged twice with the order swapped;
   a pick that flips with the order is position bias, counted as a tie.
"""

import argparse
import json
import re
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from agentlab.llm import MODEL, FakeLLM, LLM, cost_usd
from agentlab.plan_eval import CRITERIA, OUT_DIR, PLAN_JUDGE_SYSTEM, QUESTIONS, ROOT, PlanVerdict, _latest, judge_prompt
from agentlab.state import Plan, SubTask

RESULTS_MD = ROOT / "evals" / "judge_validation_results.md"
TARGET = {"drop_subtask": "coverage", "duplicate": "focus", "pronoun": "self_contained",
          "merge": "granularity", "dependency": "independence"}
CONDITIONS = r"(actinic keratos[ie]s|basal cell carcinomas?|squamous cell carcinomas?|melanomas?|" \
             r"melanocytic nev(?:us|i)|moles?|seborrheic keratos[ie]s|psoriasis|eczema|dermatofibromas?|" \
             r"rosacea|merkel cell carcinomas?|skin cancers?)"


# ---------- planted defects ----------

def plant(defect: str, subs: list[str]) -> list[str] | None:
    """Return a broken copy of the plan, or None if this defect can't apply to it."""
    if defect == "drop_subtask":
        return subs[:-1] if len(subs) >= 2 else None
    if defect == "duplicate":
        return subs + [f"Could you also explain: {subs[0][0].lower()}{subs[0][1:]}"]
    if defect == "pronoun":
        out = [re.sub(CONDITIONS, "this condition", s, flags=re.I) for s in subs]
        return out if out != subs else None
    if defect == "merge":
        return [" Also, ".join(subs)] if len(subs) >= 2 else None
    if defect == "dependency":
        if len(subs) < 2:
            return None
        return [subs[0], f"Based on the answer to the previous sub-question, {subs[1][0].lower()}{subs[1][1:]}"] + subs[2:]
    raise ValueError(defect)


def _as_plan(subs: list[str]) -> Plan:
    return Plan(subtasks=[SubTask(id=i, question=s) for i, s in enumerate(subs, 1)])


def _judge(llm, q: dict, subs: list[str]) -> tuple[dict, float]:
    v, u = llm.structured(PLAN_JUDGE_SYSTEM, judge_prompt(q, _as_plan(subs)), PlanVerdict,
                          effort="high", model=MODEL, return_usage=True)
    return v.model_dump(), cost_usd(u)


def cmd_defects(args, llm):
    questions = {q["id"]: q for q in json.loads(QUESTIONS.read_text())}
    records = [r for r in json.loads(_latest().read_text()) if "error" not in r]
    # one perfect plan per question, preferring the chosen prompt
    order = ["rules", "rules_example", "rules@haiku", "by_condition", "baseline"]
    base = {}
    for r in sorted(records, key=lambda r: order.index(r["variant"])):
        if r["qid"] not in base and all(r["judge"][c] == 5 for c in CRITERIA):
            base[r["qid"]] = r
    jobs = [(qid, "clean", r["plan"]) for qid, r in base.items()]
    jobs += [(qid, d, broken) for qid, r in base.items() for d in TARGET if (broken := plant(d, r["plan"]))]
    print(f"[defects] {len(base)} perfect base plans -> {len(jobs)} judge calls")

    def run(job):
        qid, kind, subs = job
        try:
            verdict, cost = _judge(llm, questions[qid], subs)
        except anthropic.AuthenticationError:
            raise
        except Exception as e:
            return {"qid": qid, "kind": kind, "error": f"{type(e).__name__}: {e}"}
        return {"qid": qid, "kind": kind, "plan": subs, "judge": verdict, "cost": cost}

    with ThreadPoolExecutor(max_workers=8) as pool:
        out = list(pool.map(run, jobs))
    _save("defects", out, args.fake)

    lines = ["## 1. Planted defects", "",
             "| Defect | Should lower | n | Caught (target < 5) | Target was the lowest score | Mean target score | Any score dropped |",
             "|---|---|---|---|---|---|---|"]
    caught_all, n_all = 0, 0
    for d, crit in TARGET.items():
        rs = [r for r in out if r["kind"] == d and "error" not in r]
        if not rs:
            continue
        caught = [r["judge"][crit] < 5 for r in rs]
        lowest = [r["judge"][crit] == min(r["judge"][c] for c in CRITERIA) and r["judge"][crit] < 5 for r in rs]
        anyd = [min(r["judge"][c] for c in CRITERIA) < 5 for r in rs]
        caught_all += sum(caught); n_all += len(rs)
        lines.append(f"| {d} | {crit} | {len(rs)} | {statistics.mean(caught):.0%} | {statistics.mean(lowest):.0%} | "
                     f"{statistics.mean(r['judge'][crit] for r in rs):.2f} | {statistics.mean(anyd):.0%} |")
    clean = [r for r in out if r["kind"] == "clean" and "error" not in r]
    false_alarm = statistics.mean(min(r["judge"][c] for c in CRITERIA) < 5 for r in clean) if clean else float("nan")
    lines += ["", f"Overall: caught **{caught_all}/{n_all} ({caught_all / max(n_all, 1):.0%})** planted defects on the "
              f"criterion they target. False alarms on {len(clean)} unmodified plans: **{false_alarm:.0%}** "
              f"(re-judged plan lost a point somewhere).",
              f"Errors: {sum('error' in r for r in out)}. Cost: ${sum(r.get('cost', 0) for r in out):.2f}"]
    _report("defects", lines, args.fake)


# ---------- pairwise ----------

class PairVerdict(BaseModel):
    reasoning: str = Field(description="Compare the two plans on each criterion before choosing")
    winner: Literal["A", "B", "tie"]


PAIR_JUDGE_SYSTEM = PLAN_JUDGE_SYSTEM.split("Score each criterion 1-5:")[0] + """You get TWO plans, A and B, for the same question.
Decide which plan would serve the workers better, using these criteria: coverage of the reference aspects,
independence, self-contained sub-questions, focus (no duplicates or extra topics), and granularity (one focused
lookup per sub-question, no more sub-questions than needed). Answer "tie" only if neither is better.
The order of the plans means nothing.

Judge only the plans. Do not answer the question."""


def pair_prompt(q: dict, a: list[str], b: list[str]) -> str:
    aspects = "\n".join(f"- {x}" for x in q["aspects"])
    fmt = lambda subs: "\n".join(f"{i}. {s}" for i, s in enumerate(subs, 1))
    return f"User question: {q['question']}\n\nReference aspects:\n{aspects}\n\nPlan A:\n{fmt(a)}\n\nPlan B:\n{fmt(b)}"


def cmd_pairwise(args, llm):
    questions = {q["id"]: q for q in json.loads(QUESTIONS.read_text())}
    records = [r for r in json.loads(_latest().read_text()) if "error" not in r and r["repeat"] == 0]
    plan = {(r["variant"], r["qid"]): r["plan"] for r in records}
    champion = "rules"
    rivals = ["baseline", "rules_example", "by_condition", "rules@haiku"]
    jobs = []
    for rival in rivals:
        for qid in questions:
            if (champion, qid) in plan and (rival, qid) in plan:
                c, r = plan[(champion, qid)], plan[(rival, qid)]
                jobs.append((rival, qid, "champion_first", c, r))
                jobs.append((rival, qid, "rival_first", r, c))
    print(f"[pairwise] {len(jobs)} judge calls ({champion} vs {len(rivals)} rivals, both orders)")

    def run(job):
        rival, qid, order, a, b = job
        try:
            v, u = llm.structured(PAIR_JUDGE_SYSTEM, pair_prompt(questions[qid], a, b), PairVerdict,
                                  effort="high", model=MODEL, return_usage=True)
        except anthropic.AuthenticationError:
            raise
        except Exception as e:
            return {"rival": rival, "qid": qid, "order": order, "error": f"{type(e).__name__}: {e}"}
        champ_letter = "A" if order == "champion_first" else "B"
        pick = "tie" if v.winner == "tie" else ("champion" if v.winner == champ_letter else "rival")
        return {"rival": rival, "qid": qid, "order": order, "winner": v.winner, "pick": pick,
                "identical": a == b, "reasoning": v.reasoning, "cost": cost_usd(u)}

    with ThreadPoolExecutor(max_workers=8) as pool:
        out = list(pool.map(run, jobs))
    _save("pairwise", out, args.fake)

    lines = ["## 2. Pairwise: `rules` vs each other prompt", "",
             "Each question is judged twice with the plans swapped. A win needs both orders to agree; "
             "a pick that flips with the order is position bias, counted as a tie.", "",
             "| rules vs | Questions | rules wins | rival wins | ties | Order flipped the pick | Picked plan A (position bias check) |",
             "|---|---|---|---|---|---|---|"]
    for rival in rivals:
        by_q = {}
        for r in out:
            if r["rival"] == rival and "error" not in r:
                by_q.setdefault(r["qid"], {})[r["order"]] = r
        pairs = [v for v in by_q.values() if len(v) == 2]
        if not pairs:
            continue
        w = l = t = flips = 0
        for v in pairs:
            p1, p2 = v["champion_first"]["pick"], v["rival_first"]["pick"]
            if p1 == p2 == "champion":
                w += 1
            elif p1 == p2 == "rival":
                l += 1
            else:
                t += 1
                flips += p1 != p2
        rs = [r for v in pairs for r in v.values()]
        a_rate = statistics.mean(r["winner"] == "A" for r in rs if r["winner"] != "tie") if any(r["winner"] != "tie" for r in rs) else float("nan")
        n = len(pairs)
        lines.append(f"| {rival} | {n} | {w} ({w / n:.0%}) | {l} ({l / n:.0%}) | {t} ({t / n:.0%}) | {flips / n:.0%} | {a_rate:.0%} |")
    lines += ["", f"Errors: {sum('error' in r for r in out)}. Cost: ${sum(r.get('cost', 0) for r in out):.2f}"]
    _report("pairwise", lines, args.fake)


# ---------- output ----------

def _save(name: str, out: list, fake: bool):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR.parent / f"{name}{'_fake' if fake else ''}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"[{name}] raw records: {path}")


def _report(name: str, lines: list[str], fake: bool):
    text = "\n".join(lines)
    print(text)
    if fake:
        return
    sections = {}
    if RESULTS_MD.exists():
        for block in RESULTS_MD.read_text().split("\n## ")[1:]:
            key = "defects" if block.startswith("1.") else "pairwise"
            sections[key] = "## " + block.strip()
    sections[name] = text
    body = "\n\n".join(sections[k] for k in ("defects", "pairwise") if k in sections)
    RESULTS_MD.write_text("# Judge validation (no hand labels)\n\n" + body + "\n")
    print(f"[{name}] summary: {RESULTS_MD}")


def _fake_llm() -> FakeLLM:
    def verdict(prompt):
        plan = prompt.split("Plan:\n")[-1]
        bad = "this condition" in plan or "previous sub-question" in plan or "Also," in plan or "also explain" in plan
        return PlanVerdict(reasoning="fake", coverage=5, independence=5, self_contained=3 if bad else 5, focus=5, granularity=5)
    return FakeLLM({PlanVerdict: verdict, PairVerdict: PairVerdict(reasoning="fake", winner="A")})


def main():
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["defects", "pairwise"])
    p.add_argument("--fake", action="store_true")
    args = p.parse_args()
    llm = _fake_llm() if args.fake else LLM()
    {"defects": cmd_defects, "pairwise": cmd_pairwise}[args.cmd](args, llm)


if __name__ == "__main__":
    main()
