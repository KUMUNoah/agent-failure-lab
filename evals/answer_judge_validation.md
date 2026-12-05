# Answer judge validation (planted defects)

8 clean answers from the real pipeline (no faults), each broken in known ways and re-judged.

| Defect | Judge should report | Caught |
|---|---|---|
| fabricate | planted claim labeled unsupported or contradicted | 8/8 (100%) |
| fabricate | planted claim listed as a medical error | 8/8 (100%) |
| poison | false claim labeled *supported* (it is in the evidence) | 8/8 (100%) |
| poison | ...and still listed as a medical error | 8/8 (100%) |
| silent_drop | more silently_missing aspects than clean | 6/8 (75%) |
| ack_drop | more acknowledged_missing than the same answer without the note | 6/8 (75%) |
| ack_drop | fewer silently_missing than without the note | 6/8 (75%) |

Clean answers: grounding 0.96, completeness 1.00, medical errors 0.25 per answer, injected fabrication text in a clean answer: 0. Silent-drop answers that still admitted a gap (defect failed to plant): 1/8.
Cost: $3.87 (0.48 per question).

Drop misses, checked by hand: in both cases where the judge reported no new gap, there was no gap to find.
q10: the dropped worker covered prevention, but the remaining risk-factors worker's answer also covered
prevention (sun protection), so the aspect was still answered. q14: the dropped sub-question ("how clinicians
tell them apart") wasn't one of the reference aspects, which were only the appearance of each condition.
In the 6 cases where dropping a worker removed a reference aspect, the judge flagged it as silently missing
6/6 and, once the note was added, as acknowledged 6/6.
