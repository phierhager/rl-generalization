# Measure how much earlier a protected repair can be certified

The composed feedback panel often finished fitting before the sampled recovery clock and remained in the independent audit. Replay the first 24 disclosed identities in each of three composed-feedback families and three earlier trial-allocation families under dynamics, action, inert, and misdirected challenge laws. The replay reconstructs the original learner and checks its recorded proof before testing an audit prefix. Treat audits beginning on or after the hidden edit as stable for this replay. [Composed feedback qualification](RESULTS.md#can-two-checked-feedback-corrections-improve-recovery) · [Trial allocation qualification](RESULTS.md#can-trial-allocation-recover-useful-intervention-evidence) · [Replay code](wide_transfer/protected_prefix_replay.py)

The policies and scope are fixed before the independent audit. Let $A$ indicate equal-probability candidate assignment, $D$ the first disagreement, $R$ the raw payoff, and $c$ the fixed retreat reward. The signed credit $X=2D(2A-1)(R-c)$ has conditional expectation $J(\pi)-J(b)$ under the stable reset law. Assignment leaves the public prefix unchanged until the policies disagree, so the center cancels in expectation. Paths without disagreement have zero relative credit. The range lower endpoint is $a=-2\max(c,1-c)$. Under the null that relative gain is at most $g$, a predictable bet by fraction $f$ has nonnegative factor $1+f(X-g)/(g-a)$ and conditional expectation at most one.

For risk, the factor $1+f(r-H)/(1-r)$ tests the null that the mean harm indicator $H$ is at least $r$. Apply it once to every candidate outcome and once to the candidate outcomes whose actions differed from the reference. A fixed mixture of each set of bets is valid when checked after every complete episode. Require all three mixtures to cross their thresholds together. If any of the nulls is true, an erroneous certificate requires that null's mixture to cross. The replay uses the preceding single-audit error allowance of 0.0125, a gain target of 0.02, and both risk limits at 5%. [Evidence implementation](wide_transfer/protected_prefix_evidence.py)

| Cohort | Edit or control | Recorded passes | Bank certificate passes | Prefix passes | Prefix passes with 32 extra episodes budgeted |
| --- | --- | ---: | ---: | ---: | ---: |
| Trial allocation | Dynamics | 61 / 72 | 72 / 72 | 72 / 72 | 72 / 72 |
| Trial allocation | Actions | 45 / 72 | 72 / 72 | 72 / 72 | 71 / 72 |
| Trial allocation | Misdirected challenge | 49 / 72 | 72 / 72 | 72 / 72 | 72 / 72 |
| Composed feedback | Dynamics | 29 / 72 | 70 / 72 | 70 / 72 | 64 / 72 |
| Composed feedback | Actions | 7 / 72 | 60 / 72 | 66 / 72 | 49 / 72 |
| Composed feedback | Misdirected challenge | 15 / 72 | 67 / 72 | 68 / 72 | 59 / 72 |

The existing adaptive bank certificate used the same episodes to give a second prefix comparison. For paired fixed and prefix passes, median savings before additional calibration were 4,032–4,455 interactions across the 18 audited cells. Exposure-conditional safety was the last or tied last crossing in all 213 stable composed-feedback audits. The inert challenges withheld all 144 repairs before a final audit. All 429 protected streams recorded zero candidate raw losses. [Bank certificate](wide_transfer/adaptive_trajectory_certificate.py) · [Trial allocation replay](wide_transfer/protected-prefix-allocation-replay.csv) · [Composed feedback replay](wide_transfer/protected-prefix-replay.csv)

With the original 0.0025 error allowance for the absolute-return monitor, median anchors shifted down by 0.012–0.023. The time-uniform upper bound for scope withdrawal increased by 0.026–0.078 relative to the full-audit bound. These changes make it harder to detect later invalidation from the same number of observations. [Scope monitoring](wide_transfer/scope_shift_monitor.py)

## Closed-loop development

Run the same controllers through both clocks with the prefix audit applied after repair fitting. The initial certificate, first alarm, fitted candidate, and fitting ledger matched the original run in every replay. In dynamics, sampled active repairs increased from 61 to 72 in trial allocation and from 28 to 70 in composed feedback. Mean sampled gain rose in all six families by 0.023–0.360 raw payout. All inert controls withheld repairs. [Closed-loop implementation](wide_transfer/protected_prefix_closed_loop_development.py) · [Six-family results](wide_transfer/protected-prefix-closed-loop.csv)

The closed-loop trial allocation replay encountered one raw operational loss in spin feedback under dynamics and one under the misdirected challenge at the final clock. Each condition had 24 draws. Both arms incurred zero paid losses. A new held-out comparison needs to check cumulative raw harm and exposed harm along with timely withdrawal, false alarms, and earlier gain. [Closed-loop risk counts](wide_transfer/protected-prefix-closed-loop.csv)

On simulated withdrawal streams tied to these audit counts, the common-rate change test recovered the loss of sensitivity from shorter calibration. Weak rises remained difficult to detect. Giving the detector the true rates and break time still left low power in many composed-feedback streams. [Matched change experiment](WIDE_TRANSFER_WITHDRAWAL_CHANGE_EVIDENCE.md)
