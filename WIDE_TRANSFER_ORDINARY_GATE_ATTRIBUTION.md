# Availability and policy gain limit different recovery clocks

Across 805 ordinary conditions from 161 first-assessed families and 43 studies using the common operational scorer, 89 met the 80% gain and 5% harm targets at both late clocks. Three met the joint 90% target. This is a retrospective comparison of the published first-assessment ledger at commit `73aca8f`. It uses reports with the same exposure, raw-loss and gain fields and verifies the original source digests and conditional binomial bounds. [Reproducible counts](wide_transfer/protected-ordinary-gate-attribution.csv) · [Attribution code](wide_transfer/protected_ordinary_gate_attribution.py)

The unconditional harm upper bound passed in all 805 ordinary conditions. The conditional bound passed in 441. The other 364 recorded either zero deployments in 248 cases or too few deployments to establish a 5% bound from zero losses in 116. At the registered tail of 0.00005, zero losses require at least 194 independently exposed draws. There were zero recorded conditional raw losses in this ordinary cohort. The delayed adverse laws fall outside this comparison.

## Where the service fell short

In the 441 conditions with both harm bounds met, the table counts shortfalls from 80% oracle improvement on point estimates.

| Recovery clock | Observed gain below target | Even perfect active policies would fall short at current availability | Even giving every inactive draw full oracle gain would fall short |
| --- | ---: | ---: | ---: |
| Early | 392 | 235 | 242 |
| Sampled late | 338 | 88 | 309 |
| Final | 337 | 79 | 315 |

For a condition with active share $a$ and measured operational gain $g$, each active draw can contribute at most one unit of normalized gain. Its current-availability ceiling is $a$. Keep the measured active-draw gain and give every inactive draw one unit to obtain the second generous ceiling $g+1-a$. These tests can flag the same condition. The resulting limits use measured activity and gains and leave operation assignment and policy quality combined for active draws.

By the final clock, 315 of the 337 safety-passing conditions below 80% would still fall short after assigning oracle gain to all inactive draws. At the early clock, availability alone rules out 80% in 235 conditions. At both late clocks, 103 conditions reached 80% in point estimates and 89 reached it in simultaneous lower bounds. More precise estimates could address the observed 14-condition confidence gap. Closing most of the remaining late gap requires higher returns on draws where a policy is already available, through better policies or changes to operating assignment. [First-assessment ledger snapshot](https://github.com/phierhager/rl-generalization/blob/73aca8f1235c3a386664c42d09afea46e1a7da91/wide_transfer/protected-research-ledger.csv)
