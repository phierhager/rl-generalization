# Sparse payoff can hide a recoverable public memory

The held-out parcel-sorting witness can route each package using its earlier public inspection. The observation edit merges the release readings and keeps those earlier labels distinct. The terminal payout improves only after at least six of eight correct routes. Replay the authenticated 16-reset fitting cohorts from the fixed-law comparison to see how often each logger exposes useful reward evidence. [Verified transfer result](WIDE_TRANSFER_OBSERVATION_BINDING_TRANSFER_EXTERNAL_RESULTS.md) · [Authenticated fitting comparison](WIDE_TRANSFER_OBSERVATION_PAYOFF_BINDING_RESULTS.md)

Across 256 stationary fitting episodes, 17 paid above the reference. After observation merging, the logger took one routing command at all eight releases in every episode, and just four of 256 episodes paid above the reference. The public inspection supported two or three distinct preferred commands in every episode under both laws. The pooled logger still averaged 1.92 correct routes after merging. The shortfall was in producing enough correct routes together to observe the sparse payout. [All reconstructed fitting resets](wide_transfer/observation-sparse-payoff-attribution.csv)

With independent uniform parcel grades, a pooled command gives an exact 1.47% chance of crossing the payout threshold. Assigning uniform commands independently by the earlier inspection raises it to 8.98%. Assigning distinct commands across the three inspection readings raises it to 10.76%. All three designs have the same expected number of individually correct routes, equal to two in eight. Their joint action assignments change the chance of getting informative feedback. The two memory assignments are exact calculations for the disclosed simulator, with their use in learning still to be tested. [Exact probabilities and assignment counts](wide_transfer/observation-sparse-payoff-exact.json)

Both independent executions reproduced the 160 signed candidate assessments underlying the diagnostic and the 512 fitting-reset records. The reset table SHA-256 was `8b13e59fa60d22a992c529444057af5c4537d7874a5906bfa5e66bfc986c0942`. [Reproduction](wide_transfer/observation_sparse_payoff_attribution.py)

With 16 independent episodes, the chance of seeing at least one above-reference payoff is 21.16% under pooled assignment and 83.81% under coordinated memory assignment. Reaching 95% requires 202 and 27 protected episodes respectively. For independent episodes with positive-payoff probability $p$, the chance of at least one is $1-(1-p)^n$. These counts concern seeing a payoff that can carry information about a useful policy. Identifying the better long-horizon decision still requires the variation to distinguish candidate explanations of that payoff. [Exact payoff probabilities](wide_transfer/observation-sparse-payoff-exact.json)

## Longer horizons can remove the identifying observations

Take a uniform prior over the 24 injective assignments from three public inspection labels to four commands. At each release the public inspection label is uniform. A terminal report reveals the number of correct routes once it reaches three quarters of the releases. Below that threshold the report is zero. Compute the posterior assignment set from the observed inspection sequence, logged commands and terminal report. [Exact finite enumeration](wide_transfer/offline_sparse_memory_information.py)

| Logger | Chance of a positive report at horizon 8 | Information per episode at horizon 8 | Chance of a positive report at horizon 32 | Information per episode at horizon 32 |
| --- | ---: | ---: | ---: | ---: |
| Pooled command | 1.475% | 0.0479 bits | 0.000129% | 0.00000419 bits |
| Independent commands by inspection | 8.976% | 0.4518 bits | 4.524% | 0.2492 bits |
| Distinct commands by inspection | 10.757% | 0.5942 bits | 6.799% | 0.4047 bits |

Each logger chooses each command equally often for a given grade before seeing a reward. Coordination changes which commands occur together in an episode. At horizon eight, the pooled data leave an average of 23.47 of the 24 assignments compatible with the outcome. The coordinated data leave 19.31 on average and identify the entire assignment in 7.09% of episodes. The information measure accounts for what a zero report also rules out. Two independent executions reproduced all 18 exact-enumeration rows. [Information frontier](wide_transfer/offline-sparse-memory-information.csv)
