# Protected excitation transferred across two delayed systems

The held-out study passed seven of eleven gates. Protected excitation improved baseline-relative gain in continuous parametric mode control and stochastic delayed latch exchange. The short directed return fit achieved earlier recovery in parametric mode control and beat the matched short randomized fit at both late clocks there. All 20 ordinary conditions missed the joint 80% gain and 5% harm target at the two late clocks. [Registration](WIDE_TRANSFER_PROTECTED_EXCITATION_EXTERNAL.md) · [Hosted report](https://github.com/phierhager/rl-generalization/actions/runs/49638048923/artifacts/16926414806)

| First-assessment family and nominated edit | Passive final gain | Protected excitation final gain | Short randomized final gain | Short directed final gain |
| --- | ---: | ---: | ---: | ---: |
| Native Coin Game, objective | 47.74% | 47.74% | 47.74% | 47.74% |
| Continuous parametric modes, dynamics | 5.32% | 37.26% | 38.68% | 48.50% |
| Stochastic delayed latch, observation | 32.92% | 57.68% | 54.63% | 57.88% |
| Irreversible automaton, actions | 11.98% | 11.98% | 11.98% | 11.98% |

On the parametric dynamics edit, the short directed fit reached 47.95% early gain, compared with 32.23% for protected excitation and full fitting. The simultaneous lower bound on that early lift was 7.94 percentage points. The paired lower bounds over the short randomized fit were 5.19 and 5.42 points at the sampled and final clocks. That evidence cleared the matched-budget comparison in one family. The gate required two. [Registered cells](wide_transfer/protected-excitation-external-cells.csv)

The passive arm made no delay fits on either nominated delayed edit. The primary tried a scout in all 512 draws in each. The scout opened fitting in 334 parametric dynamics draws and 504 latch observation draws. Under latch recoding, 502 draws passed a global delay check, with the last accepted lag split between two steps in 274 draws and four in 228. The exact pre-run calculation found nearly indistinguishable global lag scores under balanced contexts. The realized splits show that a positive short-sample margin can coexist with a context-dependent readout. Only three primary latch observation draws restored a delay controller by the early clock, compared with 419 by the final clock. On Coin Game and automaton synchronization the excitation routes stayed unused and all arms produced the same gains. [Stage attribution](wide_transfer/protected-excitation-external-stages-detailed.csv) · [Pre-run latch analysis](OFFLINE_TARGET_DEPENDENT_DELAY.md)

The primary harm, adverse withdrawal, scope and refusal gates passed. Its largest conditional harm upper bound in ordinary conditions was 2.49%. Across all arms there were seven raw operating loss records in five adverse latch histories, with zero paid losses and zero scope failures. Two aliased parametric draws finished with an active primary controller. Their simultaneous active-rate upper bound was 2.84%. Every inadequate-protection draw refused before spending.

The four failures were early joint 80% gain and harm, late joint 80% gain and harm, matched-budget return lift in the required two families, and the stationary false-alarm gate. The simultaneous stationary alarm upper bound in parametric control was 6.97% against a 5% threshold.

All 242 GitHub Actions jobs succeeded. The 240 authenticated scientific archives contained 15,360 matched draws and reproduced the signed report byte for byte. Independent replay matched all 95 histories, including the 30 engineering cases, 60 scientific edge cases, and five operating-loss histories. [Verification receipt](wide_transfer/protected-excitation-external-verification.json) · [Authenticated source roster](wide_transfer/protected-excitation-external-signed-sources.csv) · [Independent replays](wide_transfer/protected-excitation-external-independent-replays.csv)
