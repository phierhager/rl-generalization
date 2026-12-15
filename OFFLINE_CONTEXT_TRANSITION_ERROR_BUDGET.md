# Bound the cost of an unidentified action effect on context

Consider a binary controlled state $s$ and a public context $g$. An action $u$ sends the state deterministically to $s\mathbin{\oplus}u$. Matching the current context pays one in context zero and one tenth in context one. Both worlds flip context with probability 0.1 under reference action zero. The nominal world also flips with probability 0.1 under action one. In the alternative world, action one flips context zero with probability 0.4 and leaves context one unchanged. A logger using action zero has exactly the same complete trajectory law in both worlds at every horizon.

The greedy matching policy is optimal in the nominal world. It improves over the reference at every listed horizon beyond one in that world. In the alternative world, the gain changes sign as the horizon grows. The action now affects how often the process returns to a valuable context. [Exact evaluation](wide_transfer/context_transition_error_budget.py)

| Horizon | Nominal gain | Alternative gain | Error bound using alternative occupancy | Error budget using nominal occupancy | Robust certified gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 1.31 pp | 0.70 pp | 0.61 pp | 0.68 pp | 0.70 pp |
| 8 | 2.40 pp | 0.44 pp | 1.96 pp | 2.24 pp | 0.62 pp |
| 16 | 3.48 pp | −0.88 pp | 4.36 pp | 4.55 pp | 0.39 pp |
| 32 | 4.22 pp | −2.65 pp | 6.87 pp | 6.62 pp | 0.20 pp |
| 64 | 4.61 pp | −3.82 pp | 8.42 pp | 7.80 pp | 0.10 pp |
| 128 | 4.80 pp | −4.41 pp | 9.21 pp | 8.40 pp | 0.05 pp |

For a fixed policy, the signed return error telescopes along its trajectories in the alternative world. At each step the relevant error is the difference in context-flip probability multiplied by the difference between the two nominal continuation values. Taking absolute values gives a directional error bound. Replacing the alternative trajectory distribution with the nominal one underestimates that error from horizon 32 onward in this example. A Bellman backup that minimizes over the two context transition laws at each step guarantees the last column, even if an adversary chooses a law at every step. The guarantee is for baseline-relative expected return under the specified ambiguity set. [Exact values and budget](wide_transfer/context-transition-error-budget.csv)

An independent transition-matrix calculation reproduced both policy gains at all seven horizons.

## Test the corresponding assumption with protected randomized commands

In two disclosed latch variants, context groups were inferred from the fitted transition graph. A context either advanced independently of the current command or only after a specific randomized command. The two variants matched the marginal renewal rate under randomized fitting. Per-reading delay prediction passed in all 120 draws. A separate probe compared an action-conditional forecast of the next group with a forecast using the current readout alone. The mean independent log-score lift was −0.0040 in independent renewal and +0.1117 in command-driven renewal. The 0.05 cutoff rejected independent renewal in zero of 60 draws and detected command-driven renewal in all 60. The check measures a causal context effect under the randomized design. A complete return comparison still determines how that effect matters for the candidate policy. [Randomized contrast](wide_transfer/context_exogeneity_development.py) · [Per-draw results](wide_transfer/context-exogeneity-development.csv)

Independent execution reproduced all 120 records on draws 2267100–2267111 with SHA-256 `a259b7d9680995c1b97ee484a477282a729967469b60b1e2855c0f0ec87497b8`.
