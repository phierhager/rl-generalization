# Test which action interactions matter in two irreversible tasks

The held-out learner reached 16.37% of oracle gain on the Bloom-filter objective edit and 7.32% on the Solitaire action edit. Their best feasible public-information witnesses exceeded 98% during qualification. To locate the gap, give the analysis the exact payoff table for each of the 16 public profiles and every four-decision program. Under uniform independent actions, decompose each table into single-decision effects and two-, three-, and four-decision interactions. Select using only the terms up to the given order, then measure that program's payoff in the original table. [Held-out results](WIDE_TRANSFER_LIVE_NUMERIC_TRANSITION_PRESSURE_EXTERNAL_RESULTS.md) · [Exact decomposition](wide_transfer/irreversible_credit_order_analysis.py)

| Disclosed law | Uniform programs | Best program shared across profiles | Exact single effects by profile | Exact effects through pairs | Exact effects through triples |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bloom stationary | 56.94% | 75.06% | 89.70% | 97.88% | 100% |
| Bloom objective | 58.18% | 76.21% | 86.63% | 97.16% | 100% |
| Solitaire stationary | 43.72% | 75.05% | 83.07% | 91.47% | 100% |
| Solitaire action meanings | 43.72% | 75.05% | 83.07% | 91.47% | 100% |

The table scores native programs given each law's physical command meanings. It averages normalized program payouts over the 16 profiles before per-episode payout noise or service charges. The learner still has to discover when and what to execute, and infer how the command names map to physical actions. All 256 exact profile-and-order records reproduced. [Full decomposition](wide_transfer/irreversible-credit-order.csv)

Both nominated edits admit decisions above 80% with only the exact single-action effects. In Bloom's objective edit, those effects explain 47.1% of payoff variance. In Solitaire they explain 54.1%. The success of the chosen program therefore depends on where the error falls in the decision ranking. Exact main effects give headroom for a low-order model. Learning candidate-relevant effects from terminal returns and proving them on fresh outcomes remain separate problems. [Directional evidence analysis](OFFLINE_TERMINAL_RETURN_IDENTIFICATION.md)

## Learn credit from complete protected returns

Supply the public event markers and profile identities. Fit terminal payout from the observed programs without access to individual lot payouts. Compare independent random programs for each lot with one shared random program for all six lots in an episode. Fit shared action effects, profile-specific action effects, and profile-specific effects with shared action pairs. Evaluate each selected controller on 24 fresh protected resets. Use 16 fresh draws per law, 2309740–2309755, and matched fitting budgets of 16, 48 or 96 resets. [Acquisition and fit](wide_transfer/irreversible_credit_acquisition_development.py)

| Disclosed law with profile effects and shared pairs | 16 independent | 16 shared | 48 independent | 48 shared | 96 independent | 96 shared |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bloom stationary | 61.57% | 60.31% | 66.79% | 66.84% | 72.67% | 74.28% |
| Bloom objective | 63.75% | 68.45% | 68.83% | 71.24% | 74.47% | 76.18% |
| Solitaire stationary | 60.36% | 64.60% | 62.11% | 65.79% | 65.64% | 67.48% |
| Solitaire action meanings | 55.65% | 65.47% | 64.42% | 67.67% | 69.23% | 67.51% |

The best mean across all tested fits was 76.18% after 96 resets, or 14,496 fitting interactions, in Bloom's objective law. For the Solitaire action edit, the best result was 71.35% from the shared assignment and profile main effects at 48 resets. Shared assignment helped the earliest Solitaire fits and gave mixed gains elsewhere. All 1,152 records reproduced byte for byte. [Matched outcomes](wide_transfer/irreversible-credit-acquisition-development.csv)

With 16 profiles, four decisions and three commands, unrestricted profile-specific main effects contain 128 action contrasts. A centered regression on 96 episode payouts has rank at most 95, even with exact public markers. Credit can be shared across profiles only to the extent that the policy directions of interest follow the shared structure. This supplies a reason to compare a small set of complete programs directly before asking limited terminal evidence to learn an unrestricted policy. [Decision-direction test](OFFLINE_TERMINAL_RETURN_IDENTIFICATION.md)
