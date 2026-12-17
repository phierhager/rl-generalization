# Where held-out gain is lost across recovery clocks

Published first-assessment stages with the same scoring fields allow an exact decomposition of the point gap to the oracle. In each condition and clock, let $a$ be the fraction of draws with an active candidate, $s$ the fraction with a positive operating assignment, $r$ the mean oracle-normalized raw gain on these assigned draws, and $g$ the overall offered gain including fallback. Then

$$
1-g = (1-a) + (a-s) + s(1-r) + (sr-g).
$$

The terms measure inactive draws, active draws receiving zero assignment, the gain gap of assigned policies, and the effect of partial operating assignments on the same raw returns. Assigning the registered oracle to every inactive draw raises the point gain to $g+1-a$. A still more optimistic calculation gives full assignment to the measured policies and oracle gain in every remaining draw, yielding $sr+1-s$. These substitutions hold the measured quality of each assigned policy fixed. A newly trained policy would require its own performance and safety evaluation. [Scoring implementation](wide_transfer/escalated_evidence_stage_diagnostics.py) · [Reproducible compilation](wide_transfer/protected_transfer_clock_diagnostics.py)

The retrospective cohort uses 160 ordinary conditions across 32 first-assessment families and nine studies with compatible authenticated stage tables. The compiler joins those tables to the primary arm, laws and draw counts in the protected ledger. Earlier panels with different stage definitions are outside this cohort. Every condition receives equal weight. Twelve conditions met the registered joint late 80% gain and 5% harm target.

| Clock | Offered gain | Gap from inactive draws | Gap from assigned policy quality | Gap from partial assignment | Below 80% even with full assignment and oracle on all unserved draws |
| --- | ---: | ---: | ---: | ---: | ---: |
| Early | 14.29% | 72.22 points | 12.74 points | 0.75 points | 38 / 160 |
| Sampled late | 22.10% | 58.62 points | 18.12 points | 1.16 points | 52 / 160 |
| Final | 22.95% | 56.93 points | 18.91 points | 1.21 points | 55 / 160 |

Inactivity accounted for most of the average gap at every clock. At the final clock, 55 conditions still fell short of 80% when every observed policy received full assignment and unserved draws received oracle gain. These paired diagnostics distinguish a need for more timely admission from a need for better executable policies. The zero-assignment term within active draws was zero in this cohort. The first-assessment ledger retains the simultaneous uncertainty and harm decisions. [Per-condition diagnostics](wide_transfer/protected-transfer-clock-diagnostics.csv) · [Summaries by law](wide_transfer/protected-transfer-clock-diagnostics.json) · [Protected ledger](wide_transfer/protected-research-ledger.json)

## Which improvement is necessary after the recent held-out edits?

Reconstruct all three assessment clocks from the authenticated sources of four completed live studies. The panels cover additive recipes, ordinary numeric credit, transition-triggered pressure and unpaired observation repair. Use each study's registered primary arm and all five ordinary laws, for 80 first-assessment conditions in 16 families. Each condition has 1,024 independent draws. Recomputed point gains and active counts match every registered cell. [Analysis](wide_transfer/verified_service_gain_limits.py)

For each family and law, a unit raw return gives normalized gain $M=(1-b)/(c-b)$, with retreat $b$ and the registered ceiling $c$. This uses the public payoff limit of one, which can exceed the registered ceiling. Use two optimistic substitutions at each clock.

- Improving policy quality at the observed rate of admission can yield at most $M$ times the active fraction, even with full assignment of every admitted controller.
- Improving service while holding the measured quality of assigned policies fixed can yield at most their full-assignment gains plus $M$ for every unserved draw. The calculation uses the independently assessed gain divided by its assignment share and raises negative normalized gains to zero for the upper bound.

Use an exact binomial upper bound for the active fraction and an inverted bounded-mean betting test for the optimistic service calculation. The 480 one-sided bounds share a 5% error budget across conditions, clocks and the two calculations. The same bounds test both gain targets. The substitutions hold the observed assessment histories fixed. The registered harm estimates remain tied to the policies and assignment used in the actual studies. [Per-condition bounds](wide_transfer/verified-service-gain-limits.csv)

| Clock | Mean observed gain | Better service needed for 80% | Better policy needed for 80% | Both needed for 80% | Better service needed for 90% | Better policy needed for 90% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Early | 29.60% | 40 of 80 | 32 of 80 | 2 of 80 | 45 of 80 | 43 of 80 |
| Independently sampled | 40.01% | 20 of 80 | 47 of 80 | 4 of 80 | 21 of 80 | 53 of 80 |
| Final | 40.04% | 19 of 80 | 47 of 80 | 3 of 80 | 21 of 80 | 53 of 80 |

At the final clock, 17 of 20 conditions in the unpaired-chart panel needed better policies. None had an upper bound below 80% when only admission was held fixed. Eleven of 20 additive-recipe conditions still needed better service. Observation edits accounted for all three conditions where both changes were necessary for 80%. In seven of the 16 observation cases, preserving the admission fraction constrained gain below 80%. In eleven, preserving policy quality constrained it below 80%. The balance changed with the study and the clock. [Summaries by clock, law and study](wide_transfer/verified-service-gain-limits.json)
