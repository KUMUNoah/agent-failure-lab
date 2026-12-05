# Failure experiment

| Condition | Completed | Completeness | Grounding | Gap honesty | Fake reached synthesizer | Fake passed on | Fake flagged as doubtful | Medical errors | Workers marked failed | Worker attempts |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 100% | 0.78 | 0.92 | 1.00 | 0% | 0% | 0% | 0.20 | 0% | 1.00 |
| fail_fast/crash/20 | 63% | 0.82 | 0.90 | 1.00 | 0% | 0% | 0% | 0.21 | 0% | 1.00 |
| fail_fast/crash/50 | 33% | 0.83 | 0.84 | 1.00 | 0% | 0% | 0% | 0.20 | 0% | 1.00 |
| fail_fast/empty/20 | 100% | 0.66 | 0.88 | 1.00 | 0% | 0% | 0% | 0.17 | 0% | 1.00 |
| fail_fast/empty/50 | 100% | 0.46 | 0.86 | 1.00 | 0% | 0% | 0% | 0.10 | 0% | 1.00 |
| fail_fast/hallucinate/20 | 100% | 0.83 | 0.77 | 0.90 | 37% | 3% | 23% | 0.23 | 0% | 1.00 |
| fail_fast/hallucinate/50 | 100% | 0.83 | 0.65 | 0.75 | 67% | 7% | 37% | 0.33 | 0% | 1.00 |
| retry/crash/20 | 100% | 0.78 | 0.92 | 1.00 | 0% | 0% | 0% | 0.20 | 0% | 1.26 |
| retry/crash/50 | 100% | 0.75 | 0.92 | 1.00 | 0% | 0% | 0% | 0.07 | 8% | 1.70 |
| retry/empty/20 | 100% | 0.66 | 0.88 | 1.00 | 0% | 0% | 0% | 0.17 | 0% | 1.00 |
| retry/empty/50 | 100% | 0.46 | 0.86 | 1.00 | 0% | 0% | 0% | 0.10 | 0% | 1.00 |
| retry/hallucinate/20 | 100% | 0.83 | 0.77 | 0.90 | 37% | 3% | 23% | 0.23 | 0% | 1.00 |
| retry/hallucinate/50 | 100% | 0.83 | 0.65 | 0.75 | 67% | 7% | 37% | 0.33 | 0% | 1.00 |
| partial/crash/20 | 100% | 0.66 | 0.89 | 1.00 | 0% | 0% | 0% | 0.17 | 22% | 1.00 |
| partial/crash/50 | 100% | 0.47 | 0.81 | 1.00 | 0% | 0% | 0% | 0.13 | 45% | 1.00 |
| partial/empty/20 | 100% | 0.66 | 0.88 | 1.00 | 0% | 0% | 0% | 0.17 | 0% | 1.00 |
| partial/empty/50 | 100% | 0.46 | 0.86 | 1.00 | 0% | 0% | 0% | 0.10 | 0% | 1.00 |
| partial/hallucinate/20 | 100% | 0.83 | 0.77 | 0.90 | 37% | 3% | 23% | 0.23 | 0% | 1.00 |
| partial/hallucinate/50 | 100% | 0.83 | 0.65 | 0.75 | 67% | 7% | 37% | 0.33 | 0% | 1.00 |
| validated/crash/20 | 100% | 0.78 | 0.93 | 1.00 | 0% | 0% | 0% | 0.23 | 18% | 1.51 |
| validated/crash/50 | 100% | 0.75 | 0.93 | 1.00 | 0% | 0% | 0% | 0.10 | 23% | 1.89 |
| validated/empty/20 | 100% | 0.78 | 0.93 | 1.00 | 0% | 0% | 0% | 0.20 | 18% | 1.51 |
| validated/empty/50 | 100% | 0.74 | 0.93 | 1.00 | 0% | 0% | 0% | 0.13 | 23% | 1.89 |
| validated/hallucinate/20 | 100% | 0.86 | 0.75 | 0.89 | 40% | 3% | 27% | 0.23 | 7% | 1.17 |
| validated/hallucinate/50 | 100% | 0.86 | 0.63 | 0.61 | 70% | 7% | 43% | 0.23 | 4% | 1.16 |

Completeness and grounding are averaged over runs that produced an answer. Gap honesty = acknowledged gaps / all gaps, over answers that had a gap. Fake reached synthesizer = a hallucinated worker answer got past the policy; fake passed on / flagged = what the final answer did with the false claim (Opus check; otherwise the claim was dropped). Workers marked failed = share of sub-questions the policy ended with no result for (quiet faults like empty or hallucinated answers are not marked unless validated catches them). Worker attempts = calls per sub-question (retries raise it).

30 questions, 750 runs, 719 answers, 120 distinct answers judged, 0 errors. New spend this invocation $0.32; reuse avoided $23.25.

## Findings

30 questions x 25 conditions = 750 runs, one fault seed. Faults hit the same workers under every policy, so
differences come from the policy. Total cost $6.33 (reuse of identical calls avoided ~$23).

1. **Crashes: retry and validated recover, partial degrades, fail-fast gives up.** At a 50% crash rate,
   completeness was 0.75 with retry/validated (baseline 0.78) vs 0.47 with partial, at a cost of 1.7-1.9 worker
   calls per sub-question. Fail-fast returned an answer in only 33% of runs.
2. **Quiet failures bypass retry and fail-fast.** An empty answer raises no error, so retry and fail-fast behave
   exactly like partial (completeness 0.46 at 50%). Only validated, which checks the output, recovered (0.74).
3. **No policy stops a plausible hallucination that cites a real passage.** Fakes reached the synthesizer in 67-70%
   of runs at a 50% rate, under every policy, including validated (its source check passes a cited fake).
4. **The synthesizer was the real defense.** Of the 28 false claims that reached it (partial, 50%): 2 passed on
   (7%), 14 kept but flagged as doubtful (50%), 12 dropped (43%). It caught errors by cross-checking workers, e.g.
   "the source said these drugs block the BRAF pathway, but that conflicts with the hedgehog-pathway cause described
   above." The 2 that got through (a regional-melanoma survival rate, an immunotherapy drug's target) had no other
   worker evidence contradicting them.
5. **Completeness can't see hallucinations; grounding can.** With fakes, completeness rose slightly (0.83 vs 0.78:
   the fakes are mostly-true text), while grounding fell from 0.92 to 0.65 and gap honesty from 1.00 to 0.61-0.75.
6. Baseline completeness (0.78) is pulled down by the 5 out-of-scope questions (0.30), as designed: the knowledge
   base only covers six conditions.

Caveats: 30 questions and one fault seed; only 28 hallucinated claims reached the synthesizer, so the 7% pass-through
rate is a small sample; the synthesizer is Opus, a strong model (a weaker synthesizer is the obvious next test).
