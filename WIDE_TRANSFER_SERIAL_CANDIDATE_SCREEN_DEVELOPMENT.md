# Spend validation on the policies being considered

Across 80 fresh disclosed serial-correlation histories, comparing complete policies on protected trials lifted mean oracle gain from 69.54% to 85.69% at the same validation cost. Direct screening selected a candidate in 69 of the 80 histories, compared with 56 for the logged-return model check. The selected programs averaged roughly 99.34% gain under both methods on independent assessments. Selection availability accounted for the difference. [Matched results](wide_transfer/serial-candidate-screen-development.csv)

| Fixed law | Logged selection, gains including abstention | Direct screening, gains including abstention | Releases out of 16 |
| --- | ---: | ---: | ---: |
| Stationary | 80.72% | 80.72% | 13 → 13 |
| Dynamics | 43.46% | 93.12% | 7 → 15 |
| Objective | 80.73% | 80.73% | 13 → 13 |
| Observation | 86.92% | 86.93% | 14 → 14 |
| Command remapping | 55.88% | 86.93% | 9 → 14 |

Both procedures use eighty identical fitting resets. The logged procedure uses sixteen more randomized resets for return prediction. The direct procedure spends those sixteen on four protected returns for each of the four candidates. Within each reset index the candidates encounter the same seeded simulator disturbances. The direct screen compares absolute returns to the fitted constant policy and requires a lift of at least 0.12 on every pair and at least 0.20 on average. Both procedures decide before a separate 24-reset assessment. Use reserved draw 2323399 and fresh draws 2323400–2323415. The 192 history records reproduced byte for byte. [Matched fitting and screening implementation](wide_transfer/serial_candidate_screen_development.py)

The uninformative control makes each signal flip a fair coin independent of the latent mode while preserving probe availability and commitment rewards. Public signs then carry no information about the correct label. The logged selector declined all sixteen histories. The direct screen nominated once, with 51.74% gain on separate assessment. On that history the supposed odd-gap policy chose the same action for both extreme evidence signs. Its four screened pairs measured a 0.256 absolute mean lift that did not persist. This exposes how a small policy screen can mistake a change of constant for evidence that a representation improves decisions. The next live test must keep the existing independent certification and can check that action choices actually differ along the proposed direction. [Uninformative control and replay](wide_transfer/serial-candidate-screen-development.csv)
