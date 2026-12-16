# Frozen fresh-fit challenges missed the held-out transfer targets

The primary profile-ranked rule passed six of ten registered gates. Seven of 20 ordinary conditions met the joint 80% oracle-gain and 5% harm target at both late checkpoints. One condition, delayed-bias filtering under a dynamics edit, met the joint 90% target. None of the four nominated observation edits reached either joint target early. Transfer, early and late joint gain and harm, and preservation failed. [Frozen protocol](WIDE_TRANSFER_OBSERVATION_REFIT_TRANSFER_FREEZE.md) · [Hosted report](https://github.com/phierhager/rl-generalization/actions/runs/49753972277/artifacts/16983460410) · [Full verdict](wide_transfer/observation-refit-transfer-external-panel-verdict.json)

| Observation edit | Fresh fit final gain | Previous checked payoff final gain | Profile challenge final gain | Profile final lower bound | Payoff challenge final gain | Profile challenge early gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native Trade Comm, pure recoding | 24.87% | 36.73% | 27.70% | 24.60% | 37.37% | 12.12% |
| Stokes tracking, pure recoding | 76.71% | 80.87% | 78.73% | 76.31% | 80.85% | 46.02% |
| Record linkage, request labels removed | 10.14% | 10.14% | 11.00% | 9.30% | 11.00% | 3.30% |
| Delayed-bias filtering, recoding and objective edit | 85.78% | 88.43% | 87.73% | 85.30% | 88.39% | 41.43% |

The primary rule recertified complete proposals in 144 native-trade and 232 Stokes histories by the final checkpoint. The simultaneous lower lift against fresh fitting was 0.60 and 0.44 oracle points, respectively, against the registered five-point threshold. The payoff-ranked challenge had lower lifts of 9.08 and 2.45 points. Record linkage produced zero complete recertifications in the nominated edit. Trade Comm and record linkage already lagged the oracle in stationary conditions, reaching 64.11% and 34.77% final gain. The largest preservation shortfall was in native Trade Comm after its action edit, with a lower bound of −13.66 points against the previous checked payoff rule. [Scored cells](wide_transfer/observation-refit-transfer-external-cells.csv) · [Proposal and approval stages](wide_transfer/observation-refit-transfer-external-stages.csv)

## Timing and the quality of active policies

The early active count limited average gain even if each active policy could earn the full oracle gain. Filtering and Stokes retained 87.83% and 78.81% among active histories. Trade Comm and record linkage retained 34.29% and 13.58% among active histories. Those low gains persisted among approved candidates. [Early timing records](wide_transfer/observation-refit-transfer-external-early-timing.csv) · [Contributions from previous and fresh approvals](wide_transfer/observation-refit-transfer-external-freshness.csv)

| Observation edit | Active by the early checkpoint | Fresh approval by the early checkpoint | Fresh approval after removing fitting charge in the timing calculation | Median fitting interactions | Median audit interactions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native Trade Comm | 362 / 1,024 | 360 / 1,024 | 735 / 1,024 | 3,388 | 6,897 |
| Stokes tracking | 598 / 1,024 | 598 / 1,024 | 997 / 1,024 | 3,276 | 6,201 |
| Record linkage | 249 / 1,024 | 232 / 1,024 | 554 / 1,024 | 3,388 | 7,744 |
| Delayed-bias filtering | 483 / 1,024 | 483 / 1,024 | 924 / 1,024 | 3,528 | 6,552 |

The timing calculation holds the eventual candidate, other charges and audit outcome fixed. Among the primary complete transports still active at the final clock, the short screen indicated a 25.64-point advantage over fresh fitting in native trade and a 14.35-point advantage in Stokes. The final matched service differences were 21.26 and 8.94 points. The final difference includes both services' availability and operating shares. This comparison conditions on the transport passing selection and remaining active. [Screen and matched assessment records](wide_transfer/observation-refit-transfer-external-matched-screen.csv)

## Complete-path support under the fitting logger

In the sampled post-edit deployments with a recertified complete policy, 511 of 544 authenticated assessment trajectories had zero propensity under the fitting logger. The logger draws one command per current-and-previous reading pair in an episode. These trajectories revisited a pair and requested a different command. They accounted for 92.6% of the sampled oracle-normalized gain. The sample used the first four signed histories from each shard of both pure recodings and retained the complete repairs that were active at the final checkpoint. [Exact path replay](wide_transfer/observation-refit-external-path-support.csv)

| Family and challenge | Active complete repairs in the sample | Assessment paths with zero logger propensity | Share of measured gain from those paths |
| --- | ---: | ---: | ---: |
| Native Trade Comm, profile | 5 | 80 / 80 | 100.0% |
| Native Trade Comm, payoff | 9 | 144 / 144 | 100.0% |
| Stokes tracking, profile | 6 | 89 / 96 | 93.0% |
| Stokes tracking, payoff | 14 | 198 / 224 | 88.2% |

A second replay sampled the first two signed histories from each pure-recoding shard. The full correct decoding was available in both rankers' banks in seven of 15 recorded native-trade attempts and two of 16 Stokes attempts. In Stokes, payoff ranking selected 72 of 144 correct token assignments across the sample, compared with 50 for profile ranking. Protected outcome evidence confirmed improvement on many trajectories beyond the randomized fitting policy's support. Finding and approving a useful binding across new draws remained a separate challenge. [Mapping replay](wide_transfer/observation-refit-external-mapping-attribution.csv)

## Operating harm and withdrawal

All registered safety, exposure precision, adverse withdrawal, stationary alarm, scope and refusal gates passed. The primary rule's worst conditional harm upper bound was 1.75% and its worst unconditional upper bound was 1.62%, both in misdirected Stokes tracking. Every arm recorded nine operating raw-loss histories under adverse laws and zero paid, assessment or scope losses. Both unavailable-protection controls refused before spending an interaction in all draws. [Operating incidents](wide_transfer/observation-refit-transfer-external-incidents.csv) · [Verification](wide_transfer/observation-refit-transfer-external-verification.json)

All four arms shared the same nine operating-loss histories. Replaying each first loss with the hidden fault suppressed preserved the public prefix until the loss would have appeared. The loss became observable five interactions after commitment under aliased pressure and seven under misdirected pressure. Sixteen of the 36 arm-level triggers followed a completed post-edit check. One matched episode crossed the edit, with the triggering action six interactions after it. The observed protection kept every paid outcome at or above the reference, even when the triggering action preceded visible evidence of harm. [Exact commitment replay](wide_transfer/observation-refit-transfer-external-harm-commitment.csv)

## Reproduction

All 242 hosted jobs succeeded at `6981c90ed78a807784dfc2d6b082f1c5e15ff4ea`. The run used registration SHA-256 `de7ea2020c50d7b4b39601c1c528c150ee2998ff39996f88153d8ed07ffb6c5b`. The 240 authenticated scientific shards contained 30,720 matched histories and rebuilt all three hosted report files byte for byte. Independent replay reproduced 30 engineering histories, 60 shard-boundary histories and all nine distinct operating-loss histories. The report ZIP SHA-256 was `af2dd2cba7ba4d423eb812b2eee1c9e0eb63b9e4757ab61e3a9d88b1f8246b5f`. [Hosted run](https://github.com/phierhager/rl-generalization/actions/runs/49753972277) · [Signed sources](wide_transfer/observation-refit-transfer-external-signed-sources.csv) · [Replay records](wide_transfer/observation-refit-transfer-external-independent-replays.csv)
