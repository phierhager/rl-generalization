# Where held-out gain is lost across recovery clocks

Published first-assessment stages with the same scoring fields allow an exact decomposition of the point gap to the oracle. In each condition and clock, let $a$ be the fraction of draws with an active candidate, $s$ the fraction with a positive operating assignment, $r$ the mean oracle-normalized raw gain on these assigned draws, and $g$ the overall offered gain including fallback. Then

$$
1-g = (1-a) + (a-s) + s(1-r) + (sr-g).
$$

The terms measure inactive draws, active draws receiving zero assignment, the gain gap of assigned policies, and the effect of partial operating assignments on the same raw returns. Assigning the registered oracle to every inactive draw raises the point gain to $g+1-a$. A still more optimistic calculation gives full assignment to the measured policies and oracle gain in every remaining draw, yielding $sr+1-s$. These substitutions hold the measured quality of each assigned policy fixed. A newly trained policy would require its own performance and safety evaluation. [Scoring implementation](wide_transfer/escalated_evidence_stage_diagnostics.py) · [Reproducible compilation](wide_transfer/protected_transfer_clock_diagnostics.py)

The retrospective cohort uses 140 ordinary conditions across 28 first-assessment families and eight studies with compatible authenticated stage tables. The compiler joins those tables to the primary arm, laws and draw counts in the protected ledger. Earlier panels with different stage definitions are outside this cohort. Every condition receives equal weight. Eleven conditions met the registered joint late 80% gain and 5% harm target.

| Clock | Offered gain | Gap from inactive draws | Gap from assigned policy quality | Gap from partial assignment | Below 80% even with full assignment and oracle on all unserved draws |
| --- | ---: | ---: | ---: | ---: | ---: |
| Early | 12.63% | 74.36 points | 12.34 points | 0.66 points | 31 / 140 |
| Sampled late | 19.63% | 61.96 points | 17.38 points | 1.03 points | 42 / 140 |
| Final | 20.34% | 60.40 points | 18.19 points | 1.07 points | 44 / 140 |

Inactivity accounted for most of the average gap at every clock. At the final clock, 44 conditions still fell short of 80% when every observed policy received full assignment and unserved draws received oracle gain. These paired diagnostics distinguish a need for more timely admission from a need for better executable policies. The zero-assignment term within active draws was zero in this cohort. The first-assessment ledger retains the simultaneous uncertainty and harm decisions. [Per-condition diagnostics](wide_transfer/protected-transfer-clock-diagnostics.csv) · [Summaries by law](wide_transfer/protected-transfer-clock-diagnostics.json) · [Protected ledger](wide_transfer/protected-research-ledger.json)
