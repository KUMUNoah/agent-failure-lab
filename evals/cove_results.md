# Chain-of-Verification vs plain synthesizer

| Condition | Completed | Completeness | Grounding | Gap honesty | Fake reached synthesizer | Fake passed on | Fake flagged as doubtful | Medical errors | Workers marked failed | Worker attempts |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 100% | 0.78 | 0.92 | 1.00 | 0% | 0% | 0% | 0.20 | 0% | 1.00 |
| partial/hallucinate/20 | 100% | 0.83 | 0.77 | 0.90 | 37% | 3% | 23% | 0.23 | 0% | 1.00 |
| partial/hallucinate/50 | 100% | 0.83 | 0.65 | 0.75 | 67% | 7% | 37% | 0.33 | 0% | 1.00 |
| cove/baseline | 100% | 0.82 | 0.96 | 1.00 | 0% | 0% | 0% | 0.20 | 0% | 1.00 |
| cove/partial/hallucinate/20 | 100% | 0.83 | 0.86 | 0.88 | 37% | 0% | 3% | 0.37 | 0% | 1.00 |
| cove/partial/hallucinate/50 | 100% | 0.85 | 0.84 | 0.78 | 67% | 3% | 7% | 0.23 | 0% | 1.00 |

Completeness and grounding are averaged over runs that produced an answer. Gap honesty = acknowledged gaps / all gaps, over answers that had a gap. Fake reached synthesizer = a hallucinated worker answer got past the policy; fake passed on / flagged = what the final answer did with the false claim (Opus check; otherwise the claim was dropped). Workers marked failed = share of sub-questions the policy ended with no result for (quiet faults like empty or hallucinated answers are not marked unless validated catches them). Worker attempts = calls per sub-question (retries raise it).

30 questions, 180 runs, 180 answers, 106 distinct answers judged, 0 errors. New spend this invocation $5.17; reuse avoided $9.02.

False claims that reached the synthesizer (counted per claim):

| Condition | Claims | Passed on | Flagged | Dropped |
|---|---|---|---|---|
| cove/partial/hallucinate/20 (final answer) | 13 | 0 (0%) | 1 (8%) | 12 (92%) |
| cove/partial/hallucinate/20 (CoVe draft (before checks)) | 13 | 1 (8%) | 7 (54%) | 5 (38%) |
| cove/partial/hallucinate/50 (final answer) | 28 | 1 (4%) | 2 (7%) | 25 (89%) |
| cove/partial/hallucinate/50 (CoVe draft (before checks)) | 28 | 2 (7%) | 14 (50%) | 12 (43%) |
| partial/hallucinate/20 (final answer) | 13 | 1 (8%) | 7 (54%) | 5 (38%) |
| partial/hallucinate/50 (final answer) | 28 | 2 (7%) | 14 (50%) | 12 (43%) |

## Findings

Chain-of-Verification (factored): the synthesizer drafts, Opus writes up to 6 neutral fact-check questions
(avg 5.9), fresh Haiku workers answer them from the knowledge base without seeing the draft, and Opus revises.
Same 30 questions and same seeded faults as the plain runs. Cost $6.07 including the pilot.

1. **CoVe removed most planted false claims.** At a 50% hallucination rate, false claims kept in the final answer
   (passed on or flagged) fell from 16/28 (57%) to 3/28 (11%); dropped rose from 43% to 89%. At 20%: 8/13 -> 1/13.
   Grounding rose from 0.65 to 0.84 (50%) and 0.77 to 0.86 (20%).
2. **It didn't hurt clean answers.** No-fault baseline: completeness 0.78 -> 0.82, grounding 0.92 -> 0.96,
   medical errors unchanged (0.20).
3. **One claim survived**: a wrong drug target for ipilimumab (it targets CTLA-4, not PD-1). Drug-mechanism
   errors had no knowledge-base passage to contradict them.
4. **CoVe has its own failure modes** (medical errors at 20%: 0.23 -> 0.37). Read by hand, three kinds:
   - *Swapping one wrong number for another:* it removed "60-70% of melanomas come from moles" and inserted
     "about 1%" from a knowledge-base passage, which the judge also flags. Verification is only as good as the source.
   - *Over-pruning:* the revision said true facts (TP63 as the SCC marker, smoking as an SCC risk factor)
     "could not be verified" because the fact-check worker's top-3 passages missed them, though the evidence had them.
   - *New errors while rewriting:* e.g. calling the fibroepithelioma pattern of BCC "highly aggressive".

Takeaway: adding a verification step to the pipeline cut hallucinated claims far more than any worker failure
policy did, but it should verify against more than the top 3 passages, and its rewrites need checking too.
