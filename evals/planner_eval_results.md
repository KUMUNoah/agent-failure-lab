# Planner prompt eval (20261202-214837)

| Variant | Model | Judge score (1-5) | coverage | independence | self_contained | focus | granularity | Count in range | Out-of-scope kept | Avg sub-questions | $ / plan | s / plan | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | opus-5-5 | **4.37** | 4.98 | 5.00 | 4.93 | 3.40 | 3.53 | 20% | 100% | 3.9 | 0.0073 | 3.3 | 0 |
| rules | opus-5-5 | **4.93** | 5.00 | 5.00 | 4.98 | 4.83 | 4.82 | 100% | 100% | 2.2 | 0.0068 | 2.9 | 0 |
| rules_example | opus-5-5 | **4.93** | 4.93 | 5.00 | 5.00 | 4.87 | 4.85 | 97% | 100% | 2.3 | 0.0067 | 2.7 | 0 |
| by_condition | opus-5-5 | **4.64** | 4.95 | 5.00 | 5.00 | 4.72 | 3.52 | 73% | 100% | 1.9 | 0.0068 | 2.8 | 0 |
| rules@haiku | haiku-5-5 | **4.83** | 4.83 | 5.00 | 4.97 | 4.78 | 4.58 | 95% | 100% | 2.1 | 0.0002 | 1.9 | 0 |

Judge score by question type:

| Variant | compare | multi | out_of_scope | single | vague |
|---|---|---|---|---|---|
| baseline | 4.45 | 4.67 | 4.34 | 4.10 | 4.13 |
| rules | 4.99 | 4.99 | 4.86 | 4.94 | 4.70 |
| rules_example | 4.99 | 4.97 | 4.84 | 4.94 | 4.80 |
| by_condition | 4.90 | 4.21 | 4.48 | 4.87 | 4.63 |
| rules@haiku | 4.80 | 4.97 | 4.72 | 4.97 | 4.47 |

300 plans, total API cost $5.33
