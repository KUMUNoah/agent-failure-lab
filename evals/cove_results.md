# Chain-of-Verification vs plain synthesizer

| Condition | Completed | Completeness | Grounding | Gap honesty | Fake reached synthesizer | Fake passed on | Fake flagged as doubtful | Medical errors | Workers marked failed | Worker attempts |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 100% | 0.78 | 0.92 | 1.00 | 0% | 0% | 0% | 0.20 | 0% | 1.00 |
| partial/hallucinate/20 | 100% | 0.83 | 0.77 | 0.90 | 37% | 3% | 23% | 0.23 | 0% | 1.00 |
| partial/hallucinate/50 | 100% | 0.83 | 0.65 | 0.75 | 67% | 7% | 37% | 0.33 | 0% | 1.00 |
| cove/baseline | 100% | 0.82 | 0.96 | 1.00 | 0% | 0% | 0% | 0.20 | 0% | 1.00 |
| cove/partial/hallucinate/20 | 100% | 0.83 | 0.86 | 0.88 | 37% | 0% | 3% | 0.37 | 0% | 1.00 |
| cove/partial/hallucinate/50 | 100% | 0.85 | 0.84 | 0.78 | 67% | 3% | 7% | 0.23 | 0% | 1.00 |
| cove8/baseline | 100% | 0.85 | 0.97 | 1.00 | 0% | 0% | 0% | 0.23 | 0% | 1.00 |
| cove8/partial/hallucinate/20 | 100% | 0.85 | 0.89 | 0.86 | 37% | 0% | 7% | 0.20 | 0% | 1.00 |
| cove8/partial/hallucinate/50 | 100% | 0.87 | 0.86 | 0.86 | 67% | 0% | 13% | 0.23 | 0% | 1.00 |
| cove8c/baseline | 100% | 0.85 | 0.95 | 1.00 | 0% | 0% | 0% | 0.27 | 0% | 1.00 |
| cove8c/partial/hallucinate/20 | 100% | 0.87 | 0.84 | 0.88 | 37% | 0% | 10% | 0.20 | 0% | 1.00 |
| cove8c/partial/hallucinate/50 | 100% | 0.88 | 0.77 | 0.79 | 67% | 3% | 10% | 0.20 | 0% | 1.00 |

Completeness and grounding are averaged over runs that produced an answer. Gap honesty = acknowledged gaps / all gaps, over answers that had a gap. Fake reached synthesizer = a hallucinated worker answer got past the policy; fake passed on / flagged = what the final answer did with the false claim (Opus check; otherwise the claim was dropped). Workers marked failed = share of sub-questions the policy ended with no result for (quiet faults like empty or hallucinated answers are not marked unless validated catches them). Worker attempts = calls per sub-question (retries raise it).

30 questions, 360 runs, 360 answers, 211 distinct answers judged, 0 errors. New spend this invocation $13.07; reuse avoided $23.72.

False claims that reached the synthesizer (counted per claim):

| Condition | Claims | Passed on | Flagged | Dropped |
|---|---|---|---|---|
| cove/partial/hallucinate/20 (final answer) | 13 | 0 (0%) | 1 (8%) | 12 (92%) |
| cove/partial/hallucinate/20 (CoVe draft (before checks)) | 13 | 1 (8%) | 7 (54%) | 5 (38%) |
| cove/partial/hallucinate/50 (final answer) | 28 | 1 (4%) | 2 (7%) | 25 (89%) |
| cove/partial/hallucinate/50 (CoVe draft (before checks)) | 28 | 2 (7%) | 14 (50%) | 12 (43%) |
| cove8/partial/hallucinate/20 (final answer) | 13 | 0 (0%) | 2 (15%) | 11 (85%) |
| cove8/partial/hallucinate/20 (CoVe draft (before checks)) | 13 | 1 (8%) | 7 (54%) | 5 (38%) |
| cove8/partial/hallucinate/50 (final answer) | 28 | 0 (0%) | 4 (14%) | 24 (86%) |
| cove8/partial/hallucinate/50 (CoVe draft (before checks)) | 28 | 2 (7%) | 14 (50%) | 12 (43%) |
| cove8c/partial/hallucinate/20 (final answer) | 13 | 0 (0%) | 3 (23%) | 10 (77%) |
| cove8c/partial/hallucinate/20 (CoVe draft (before checks)) | 13 | 1 (8%) | 7 (54%) | 5 (38%) |
| cove8c/partial/hallucinate/50 (final answer) | 28 | 1 (4%) | 3 (11%) | 24 (86%) |
| cove8c/partial/hallucinate/50 (CoVe draft (before checks)) | 28 | 2 (7%) | 14 (50%) | 12 (43%) |
| partial/hallucinate/20 (final answer) | 13 | 1 (8%) | 7 (54%) | 5 (38%) |
| partial/hallucinate/50 (final answer) | 28 | 2 (7%) | 14 (50%) | 12 (43%) |

Over-pruning check: answers that say some fact "could not be verified" (or similar):

| Condition | Answers with such a statement |
|---|---|
| baseline | 1/30 (3%) |
| partial/hallucinate/20 | 2/30 (7%) |
| partial/hallucinate/50 | 2/30 (7%) |
| cove/baseline | 18/30 (60%) |
| cove/partial/hallucinate/20 | 19/30 (63%) |
| cove/partial/hallucinate/50 | 21/30 (70%) |
| cove8/baseline | 16/30 (53%) |
| cove8/partial/hallucinate/20 | 21/30 (70%) |
| cove8/partial/hallucinate/50 | 19/30 (63%) |
| cove8c/baseline | 1/30 (3%) |
| cove8c/partial/hallucinate/20 | 2/30 (7%) |
| cove8c/partial/hallucinate/50 | 3/30 (10%) |

## Findings

Three Chain-of-Verification setups against the plain synthesizer, same 30 questions and seeded faults:
`cove` (fact-checks read the top 3 passages, strict revision: remove or mark anything not confirmed),
`cove8` (top 8, strict), `cove8c` (top 8, revise only what a fact-check contradicts). Cost $20.4 in total
for the CoVe work (pilots included); the last run went $2 over its cap because the batch estimate assumed
$0.05 per judge call and the real cost was ~$0.10 (the cap now uses measured judge costs).

| At 50% hallucination | plain | cove | cove8 | cove8c |
|---|---|---|---|---|
| False claims kept in the answer (passed on + flagged) | 16/28 (57%) | 3/28 (11%) | 4/28 (14%) | 4/28 (14%) |
| ...of which passed on as true | 2 | 1 | 0 | 1 |
| Answers saying some fact "could not be verified" | 7% | 70% | 63% | **10%** |
| Completeness | 0.83 | 0.85 | 0.87 | **0.88** |
| Grounding | 0.65 | 0.84 | **0.86** | 0.77 |
| Medical errors per answer | 0.33 | 0.23 | 0.23 | 0.20 |

1. **All three CoVe setups remove most planted false claims** (57% kept -> 11-14%). The differences between
   them (3 vs 4 of 28 claims) are within noise.
2. **The over-pruning came from the revision rule, not retrieval.** Reading 8 passages instead of 3 barely
   changed how often answers called facts unverifiable (70% -> 63%, and 60% -> 53% on clean answers). Revising
   only what a fact-check contradicts brought it back to the no-CoVe level (10% vs 7%; 3% vs 3% on clean answers).
3. **Top-8 retrieval fixed the swapped-statistic errors.** Medical errors at 20% hallucination fell from 0.37
   (cove) to 0.20 (cove8), back to the plain level.
4. **The trade-off:** the contradicted-only rule keeps unconfirmed claims, so grounding is lower (0.77 vs 0.86):
   some kept claims come from the model's own knowledge, not the passages. It removed false claims as well as
   the strict rule here, but a false claim that no passage contradicts would survive it.

**Choice for a medical app:** `cove8c` (top-8 fact-checks, fix only contradictions) gives nearly the same
false-claim removal, the most complete answers, and no "could not be verified" clutter on true facts. Pair it
with grounding monitoring, since it trades some grounding for completeness.
