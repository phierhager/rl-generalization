# Repeated readings expanded the gain available from the same training episodes

On 768 fresh protected draws, a common recurrence rule improved terminal-return policy gain by at least 25 simultaneous confidence points in each of the three disclosed conditions. It used the same 96 source episodes in both arms. The extended guard supported at least 80% gain for every guarded public witness. The terminal-return learner still fell short of 80% in all three cases, so the primary gate failed. [Registered protocol](WIDE_TRANSFER_LOCAL_SCOPE_REPLICATED_READING_SUPPORT.md) · [Authenticated report](https://github.com/phierhager/rl-generalization/actions/runs/50548891081/artifacts/17334118872)

| Disclosed change | Fixed terminal fit | Expanded terminal fit | Paired lift lower bound | Expanded guarded witness | Guarded-witness lower bound | Mean expanded readings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Garnet commands | 30.67% | 60.11% | 25.09 points | 97.93% | 94.80% | 194.4 |
| Remanent dynamics | 13.47% | 67.85% | 49.10 points | 92.22% | 89.14% | 202.0 |
| Packet observation recoding | 7.18% | 37.15% | 25.39 points | 88.65% | 85.81% | 639.7 |

The exact mean native Garnet limit increased from 57.96% to 98.00%, with a simultaneous lower bound of 94.87% under the expanded guard. The expanded Garnet teacher fit earned 97.93%, identical to the guarded witness on all 256 draws. Teacher-label gains were 92.23% in remanent control and 88.50% in packet control. The teacher lift lower bounds over expanded terminal fits were 33.24, 20.07 and 46.32 points in Garnet, remanent and packet control, respectively. The full-witness lower bounds cleared 95% in all three cases with the larger cohort. [Simultaneous intervals](wide_transfer/local-scope-replicated-reading-support-cells.csv) · [Registered verdict](wide_transfer/local-scope-replicated-reading-support-verdict.json)

The fixed vocabulary withheld useful decisions despite repeated evidence of those readings in the training episodes. Expanding the vocabulary recovered feasible gain without additional protected interactions. The larger gaps between expanded terminal fits and teacher fits concern the decisions learned from terminal feedback within the broadened guard. The study used neutral protected resets and fully edited laws. Live transfer requires current gain and harm evidence at the release and recovery clocks. [Earlier live safety and adaptation results](WIDE_TRANSFER_LIVE_LOCAL_SCOPE_TRANSFER_EXTERNAL_RESULTS.md)

## Where the exact Garnet guard loses value

The fixed-scope optimum falls 41.24 points below unrestricted play. Forward propagation of the exact constrained policy attributes 38.97 points to forced reference decisions at unsupported readings and 2.27 points to lower-credit decisions at supported readings. Expansion reduces those losses to 0.96 and 0.24 points. Planning around future unsupported observations improved gain over the greedy guarded witness by 0.92 points at fixed scope and 0.06 points after expansion. In this native law, nearly all of the exact shortfall came from the readings the guard blocked along the policies’ own trajectories. The calculation reproduced every sealed exact gain across 256 vocabularies per arm. [Exact occupancy decomposition](wide_transfer/garnet-guard-value-loss.csv) · [Reproduction](wide_transfer/garnet_guard_value_loss.py)

## Which trained paths went beyond the logger’s action support?

Replay both authenticated endpoints of all 24 scientific shards to inspect the protected assessment trajectories. The source scout assigns one command to each current and previous reading pair within an episode. A complete policy path with two commands at the same pair therefore has zero action likelihood under the scout. The following gain contributions average across the full assessment cohort, assigning zero contribution to paths outside the indicated group. [Boundary replay and paths](wide_transfer/local-scope-replicated-reading-support-paths.csv) · [Reproduction](wide_transfer/replicated_scope_path_support.py)

| Expanded terminal fit | Zero-likelihood complete paths | Gain from those paths | Total gain | Non-reference choices with zero training count |
| --- | ---: | ---: | ---: | ---: |
| Garnet commands | 1,024/1,024 | 59.84 points | 59.84 points | 966/109,021 |
| Remanent dynamics | 738/1,024 | 50.53 points | 68.35 points | 49,679/126,134 |
| Packet observation recoding | 762/1,024 | 27.62 points | 36.15 points | 51,901/139,310 |

In ordinary Garnet, retaining only commands that earn native credit reduced the zero-likelihood count to 36 of 1,024 and the associated gain to 2.23 points. Between-turn decisions influence the full path likelihood even when they have zero influence on the nominal native payoff. The separate adverse replays found two raw losses triggered between native turns. Measuring gain and harm can therefore require evidence about different parts of the same path. [Protected path replay](wide_transfer/local-scope-replicated-reading-support-paths.csv) · [Authenticated adverse commitments](wide_transfer/live-local-scope-transfer-external-loss-commitments.json)

## Artifact verification

All 26 GitHub Actions jobs succeeded. The 24 scientific archives, engineering archive and hosted report authenticated. All three reserved identities and both boundaries of each scientific shard reproduced exactly. Independent assembly matched all three hosted report files. [Workflow](https://github.com/phierhager/rl-generalization/actions/runs/50548891081) · [Archive receipts](wide_transfer/local-scope-replicated-reading-support-signed-source-receipts.csv) · [Independent histories](wide_transfer/local-scope-replicated-reading-support-independent-replays.csv) · [Verification](wide_transfer/local-scope-replicated-reading-support-verification.json)
