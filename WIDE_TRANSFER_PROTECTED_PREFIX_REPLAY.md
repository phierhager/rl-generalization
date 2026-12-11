# Measure how much earlier a protected repair can be certified

The composed feedback panel often finished fitting before the sampled recovery clock and remained in the independent audit. Replay the original audit order for the first 24 disclosed identities in each of three families under dynamics, action, inert, and misdirected challenge laws. The replay reconstructs the original selected learner through both clocks and checks its recorded proof before testing an audit prefix. Treat audits beginning on or after the hidden edit as stable for this replay. [Original qualification](RESULTS.md#can-two-checked-feedback-corrections-improve-recovery) · [Replay code](wide_transfer/protected_prefix_replay.py)

The policies and scope are fixed before the independent audit. Let $A$ indicate equal-probability candidate assignment, $D$ the first disagreement, $R$ the raw payoff, and $c$ the fixed retreat reward. The signed credit $X=2D(2A-1)(R-c)$ has conditional expectation $J(\pi)-J(b)$ under the stable reset law. Assignment leaves the public prefix unchanged until the policies disagree, so the center cancels in expectation. Paths without disagreement have zero relative credit. The range lower endpoint is $a=-2\max(c,1-c)$. Under the null that relative gain is at most $g$, a predictable bet by fraction $f$ has nonnegative factor $1+f(X-g)/(g-a)$ and conditional expectation at most one.

For risk, the factor $1+f(r-H)/(1-r)$ tests the null that the mean harm indicator $H$ is at least $r$. Apply it once to every candidate outcome and once to the candidate outcomes whose actions differed from the reference. A fixed mixture of each set of bets is valid when checked after every complete episode. Require all three mixtures to cross their thresholds together. If any of the nulls is true, an erroneous certificate requires that null's mixture to cross. The replay uses the preceding single-audit error allowance of 0.0125, a gain target of 0.02, and both risk limits at 5%. [Evidence implementation](wide_transfer/protected_prefix_evidence.py)

| Edit or control | Recorded audit passed by sampled clock | Prefix passed by sampled clock | Prefix passed with 32 extra episodes budgeted for calibration |
| --- | ---: | ---: | ---: |
| Dynamics | 29 / 72 | 70 / 72 | 64 / 72 |
| Actions | 7 / 72 | 66 / 72 | 49 / 72 |
| Misdirected challenge | 15 / 72 | 68 / 72 | 59 / 72 |
| Inert challenge | 0 / 72 | 0 / 72 | 0 / 72 |

For paired passes, median savings before additional calibration were 4,116–4,455 interactions across the nine audited cells. Exposure-conditional safety was the last or tied last crossing in all 213 stable audits. The inert challenges withheld repair before the final audit. There were zero raw candidate losses in those 213 protected streams. Earlier live use still requires a separate assessment of cumulative risk. [Replay summary](wide_transfer/protected-prefix-replay.csv)

At the earlier crossings, the median absolute-return monitor anchor shifted down by 0.011–0.016 across cells. The corresponding time-uniform upper bound for scope withdrawal increased by 0.042–0.078 relative to the original full-audit bound. A quicker certificate can therefore weaken the probe that detects later invalidation. Test the full change with fresh environments and retain the earlier and final gain, cumulative raw risk, exposed harm, timely withdrawal, and stationary false-alarm gates. [Scope monitoring](wide_transfer/scope_shift_monitor.py)
