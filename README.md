# agent-failure-lab

**What happens to a multi-agent pipeline's final answer when one worker fails, and which failure-handling policy protects it best?**

A LangGraph pipeline answers dermatology questions: a planner (Claude Opus 5.5) splits the question into sub-questions, parallel workers (Claude Haiku 5.5) answer them, a synthesizer merges the answers, and an LLM judge grades the result. Seeded fault injection (crash, timeout, empty answer, hallucination) breaks workers on purpose so failure policies (fail-fast, retry, partial, validated) can be compared on the same failures.

```
START -> planner --Send x N--> worker (parallel) -> synthesizer -> judge -> END
```

## Results so far: choosing the planner prompt by eval

5 planner prompts x 30 hand-written questions x 2 repeats = 300 plans, scored by exact checks and a blind, rubric-based LLM judge.

| Prompt | Judge (1-5) | Sub-question count in expected range | Avg sub-questions | $ / plan |
|---|---|---|---|---|
| one-line baseline | 4.37 | 20% | 3.9 | 0.0073 |
| **rules (chosen)** | **4.93** | **100%** | 2.2 | 0.0068 |
| rules + worked example | 4.93 | 97% | 2.3 | 0.0067 |
| one sub-question per condition | 4.64 | 73% | 1.9 | 0.0068 |
| rules on Haiku 5.5 | 4.83 | 95% | 2.1 | 0.0002 |

**Is the judge trustworthy?** Checked without hand labels:
- **Planted defects:** perfect plans were broken in one known way each. The judge lowered the targeted criterion on **118/119 (99%)**, with 4% false alarms on unmodified plans.
- **Pairwise, both orders:** the chosen prompt beat the baseline on 28/30 questions with 0 losses.

Details: [`evals/planner_eval_results.md`](evals/planner_eval_results.md), [`evals/judge_validation_results.md`](evals/judge_validation_results.md), and the design write-up in [`DESIGN.md`](DESIGN.md).

## Answer judge

The judge labels each claim (supported / unsupported / contradicted against the retrieved evidence) and each aspect of the question (answered / acknowledged as missing / silently missing), and lists medical errors separately; scores are computed from the labels. On planted defects in 8 real pipeline answers it labeled every injected false claim contradicted (8/8), kept "in the evidence" separate from "medically true" (8/8), and caught every hidden and every acknowledged gap where one was really removed (6/6 each). Details: [`evals/answer_judge_validation.md`](evals/answer_judge_validation.md).

## The failure experiment

750 runs: 4 failure policies x 3 fault types (crash, empty answer, plausible hallucination citing a real passage) x 2 fault rates, plus a no-fault baseline, on 30 questions. Full table and findings: [`evals/experiment_results.md`](evals/experiment_results.md).

| At a 50% fault rate | Completeness (baseline 0.78) | Notes |
|---|---|---|
| Crash: partial | 0.47 | keeps going with what's left |
| Crash: retry / validated | 0.75 | 1.7-1.9 worker calls per sub-question |
| Crash: fail-fast | answers only 33% of runs | |
| Empty answer: retry / fail-fast / partial | 0.46 | nothing raises, so they can't tell |
| Empty answer: validated | 0.74 | the only policy that checks output |
| Plausible hallucination: any policy | 0.83-0.86 | grounding 0.92 -> 0.65; fakes reach the synthesizer in 67-70% of runs |

**No policy stopped plausible hallucinations; the synthesizer did.** Of 28 false claims that reached it, it passed on 2 (7%), flagged 14 as doubtful and dropped 12, mostly by noticing that workers' evidence disagreed. The two that got through had no contradicting evidence.

**Adding Chain-of-Verification** ([Dhuliawala et al., 2023](https://arxiv.org/abs/2309.11495)) to the synthesizer cut false claims kept in the final answer from 57% to 11% (16/28 -> 3/28) at a 50% hallucination rate, raised grounding from 0.65 to 0.84, and didn't hurt clean answers. It had its own failure modes, which a follow-up isolated one change at a time:
- *Swapping one wrong statistic for another* from the knowledge base: fixed by letting fact-checks read 8 passages instead of 3 (medical errors 0.37 -> 0.20).
- *Calling true facts "could not be verified"* in 60-70% of answers: caused by the strict revision rule, not retrieval (top-8 barely helped). Revising only what a fact-check contradicts brought it to 10%, kept false-claim removal (14% kept vs 11%), and gave the most complete answers, at some cost in grounding (0.77 vs 0.86).

Details: [`evals/cove_results.md`](evals/cove_results.md).

Cost: $6.33 for 750 runs, by caching identical model calls (avoided ~$23) and judging through the Batch API.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest                                       # offline tests, no API key
echo 'ANTHROPIC_API_KEY=...' > .env
cd src && ../.venv/bin/python -m agentlab.plan_eval run --fake   # free wiring check
../.venv/bin/python -m agentlab.plan_eval run --repeats 2        # real run (~$5)
../.venv/bin/python -m agentlab.meta_eval defects                # judge validation (~$2)
../.venv/bin/python -m agentlab.meta_eval pairwise               # head-to-head (~$2.50)
```
