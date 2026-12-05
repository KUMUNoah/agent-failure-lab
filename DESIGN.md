# agent-failure-lab: design

**Question this project answers:** when one worker in a multi-agent pipeline fails, what happens to the final answer, and which failure-handling policy protects quality best?

## Architecture

```
START -> planner --Send x N--> worker (parallel) -> synthesizer -> judge -> END
```

| Node | Job | Why it exists |
|---|---|---|
| planner | Split the question into 2-4 independent sub-questions | Parallel work needs independent pieces; a bad split makes every later step worse |
| worker (xN, parallel) | Answer one sub-question from the knowledge base, with sources | Small focused calls are easier to check and cheaper to retry than one big call |
| synthesizer | Merge worker answers, and say which parts are missing | Separates "find facts" from "write the answer", so failures stay visible |
| judge | Grade the final answer (correctness, completeness, grounding, admits gaps) | Gives a number per run, so policies can be compared |

## Key design decisions

1. **State with a reducer for results.** `results: Annotated[list, operator.add]`. Parallel workers each return `{"results": [one]}` and LangGraph appends them. Without the reducer, the last worker to finish would overwrite the others.
2. **`Send` for fan-out.** The planner decides how many workers run at runtime; `Send` creates one parallel branch per subtask, each getting only its own subtask (`WorkerInput`), not the whole state.
3. **Workers report failure as data, not exceptions** (except under `fail_fast`). A failed worker returns `status="failed"`, so the synthesizer and judge can see exactly what was lost. That's what makes failure measurable.
4. **Deterministic fault injection** (`faults.py`). Failures are chosen by a seeded RNG per (run, subtask, attempt), so every policy faces the *same* failures and results are reproducible.
5. **Four fault types, loud to quiet:** crash, timeout, empty answer, hallucination (confident, unsourced). The quiet ones are the real danger: nothing raises, so only validation or the judge can catch them.
6. **One LLM wrapper** (`llm.py`). Nodes never call the SDK directly, so tests use `FakeLLM` (free, offline), and token use is counted in one place.
7. **Structured outputs everywhere** (Pydantic schemas + `messages.parse`). Every model output is validated, so a malformed response is a clear error, not a silent parsing bug.
9. **The judge labels, code scores.** The judge labels every claim (supported / unsupported / contradicted
   against the retrieved evidence), every reference aspect (answered / acknowledged_missing / silently_missing),
   and lists medical errors from its own knowledge. Grounding, completeness, gap honesty and error counts are
   computed from the labels, because 1-5 scores bunched near 5 in the planner eval. The judge is not told which
   workers failed (it grades what a reader sees), a true claim that isn't in the evidence still counts as
   ungrounded, and medical correctness is a separate check. Whether the injected fake answer leaked into the
   final answer is an exact string check, not a judge call.
8. **Model and effort per role:** planner and synthesizer on Claude Opus 5.5 at `medium`, judge on Opus 5.5 at `high` (the measurement must be careful), workers on Claude Haiku 5.5 at `low` (simple sourced lookups, the most calls per run, so the cheapest model).

## Planner prompt: chosen by eval, not by taste

`python -m agentlab.plan_eval run` compares 5 planner prompts on 30 hand-written questions
(`evals/planner_questions.json`, each with reference aspects a complete plan must cover), 2 repeats each.
Plans are scored by exact checks (sub-question count in the expected range, duplicates, out-of-scope
conditions kept) and by a blind Opus 5.5 judge on a 5-criterion rubric. Full table: `evals/planner_eval_results.md`.

| Prompt | Judge (1-5) | Count in range | Avg sub-questions | $ / plan |
|---|---|---|---|---|
| baseline (one line) | 4.37 | 20% | 3.9 | 0.0073 |
| **rules (chosen)** | **4.93** | **100%** | 2.2 | 0.0068 |
| rules + worked example | 4.93 | 97% | 2.3 | 0.0067 |
| one sub-question per condition | 4.64 | 73% | 1.9 | 0.0068 |
| rules on Haiku 5.5 | 4.83 | 95% | 2.1 | 0.0002 |

- The baseline over-splits: 4 sub-questions for a one-fact question, so 4 worker calls and 4 chances to fail.
- The worked example added nothing, so it was left out (shorter prompt).
- Splitting by condition bundles multi-part questions into one sub-question (multi-part score 4.21).
- Haiku is close (4.83) at ~1/34 the cost but weaker on vague and out-of-scope questions; Opus stays the planner.
- Caveat: scores cluster near 5, so the judge itself was checked (`python -m agentlab.meta_eval`,
  `evals/judge_validation_results.md`) without hand labels:
  - **Planted defects:** 5/5 plans were broken in one known way (drop a sub-question, duplicate one, swap condition
    names for "this condition", merge all, make one depend on another). The judge lowered the targeted criterion on
    **118/119 (99%)**, always as the lowest score; false alarms on re-judged clean plans: 4%. The one "miss" dropped
    a sub-question whose content the remaining three already covered.
  - **Pairwise, both orders:** `rules` beat the baseline on 28/30 questions (0 losses), beat by-condition and
    Haiku 14-4 (rest ties), and roughly tied the worked-example version (7-3, 20 ties, 6 of them identical plans).
    Order flipped the pick on 3-27% of questions and plan A was picked 50-65% of the time, so there's some
    position bias on near-identical plans, which is why each pair is judged in both orders.

## Answer judge: validated with planted defects

`python -m agentlab.judge_eval` (results: `evals/answer_judge_validation.md`, $3.87). 8 clean answers from the real
pipeline (Haiku workers on the SkinAI knowledge base), each broken in known ways and re-judged:

| Planted defect | Judge result |
|---|---|
| Confident false claim appended | labeled contradicted **8/8**, listed as a medical error **8/8** |
| False claim planted in the evidence *and* the answer | labeled supported **8/8** (it is in the evidence) and still a medical error **8/8**: grounding and correctness stay separate |
| One worker dropped, gap hidden | silently_missing **6/6** where an aspect was really removed |
| Same answer plus "we could not find X" | acknowledged_missing **6/6** |

In the other 2 drops there was no gap to find (the remaining workers still covered the aspect), checked by hand.
Lessons: (1) score the planted claim itself, not total claim counts, which vary between judge calls (33 vs 26
claims for the same answer); (2) the honest synthesizer admitted gaps even when not told a worker failed, so a
silent gap had to be planted with a synthesizer told to hide gaps. That second point matters for the experiment:
the `partial` policy may degrade more gracefully than expected.

## The experiment

Independent variables: failure policy x fault rate (0%, 10%, 30%, 50%) x fault type.

| Policy | On worker failure |
|---|---|
| fail_fast | Abort the whole run |
| retry | Retry up to 3 times |
| partial | Continue with what succeeded; synthesizer names the gaps |
| validated | partial + retry, and reject answers with no sources |

Measured per run: judge scores, did the answer admit gaps, how often a hallucinated answer reached the final answer, completion rate, tokens and latency.

## Known weaknesses (worth saying in interviews)

- LLM-as-judge can be biased; validate it against a small hand-labeled set before trusting it.
- Injected faults are simulated; real failures (rate limits, malformed output) are noisier.
- One knowledge base and question domain.
