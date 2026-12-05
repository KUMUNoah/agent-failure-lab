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

**Next:** run the failure-policy experiment (policies x fault rates x fault types).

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
