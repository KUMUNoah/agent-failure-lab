# Judge validation (no hand labels)

## 1. Planted defects

| Defect | Should lower | n | Caught (target < 5) | Target was the lowest score | Mean target score | Any score dropped |
|---|---|---|---|---|---|---|
| drop_subtask | coverage | 21 | 95% | 95% | 2.81 | 100% |
| duplicate | focus | 28 | 100% | 100% | 2.93 | 100% |
| pronoun | self_contained | 28 | 100% | 100% | 1.04 | 100% |
| merge | granularity | 21 | 100% | 100% | 1.38 | 100% |
| dependency | independence | 21 | 100% | 100% | 3.00 | 100% |

Overall: caught **118/119 (99%)** planted defects on the criterion they target. False alarms on 28 unmodified plans: **4%** (re-judged plan lost a point somewhere).
Errors: 0. Cost: $1.71

## 2. Pairwise: `rules` vs each other prompt

Each question is judged twice with the plans swapped. A win needs both orders to agree; a pick that flips with the order is position bias, counted as a tie.

| rules vs | Questions | rules wins | rival wins | ties | Order flipped the pick | Picked plan A (position bias check) |
|---|---|---|---|---|---|---|
| baseline | 30 | 28 (93%) | 0 (0%) | 2 (7%) | 3% | 51% |
| rules_example | 30 | 7 (23%) | 3 (10%) | 20 (67%) | 27% | 65% |
| by_condition | 30 | 14 (47%) | 4 (13%) | 12 (40%) | 17% | 50% |
| rules@haiku | 30 | 14 (47%) | 4 (13%) | 12 (40%) | 17% | 52% |

Errors: 0. Cost: $2.49
