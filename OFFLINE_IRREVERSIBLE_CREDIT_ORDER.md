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

## Spend the second half of the fitting budget on three programs

Fit a policy model from 32 shared-program episodes. Choose three complete programs greedily by their predicted combined payoff across public profiles. Compare an unrestricted fit using 32 more shared-program episodes, ranking the three nominated programs by the frozen predictions, and ranking them with 32 terminal returns from uniform random assignments of the bank within each episode. The measured rank fits candidate and profile-specific return corrections to the frozen prediction. Each protected evidence budget is 9,664 interactions, followed by 24 independent assessment resets. [Program bank comparison](wide_transfer/irreversible_program_bank_development.py)

| Disclosed law, fresh draws 2309780–2309795 | Unrestricted fit | Frozen bank rank | Measured bank rank | Oracle for the nominated bank |
| --- | ---: | ---: | ---: | ---: |
| Bloom stationary | 70.94% | 66.08% | 73.00% | 80.47% |
| Bloom objective | 71.55% | 65.04% | 73.59% | 78.99% |
| Solitaire stationary | 68.73% | 67.42% | 76.94% | 79.79% |
| Solitaire action meanings | 65.31% | 67.42% | 79.26% | 83.62% |

Measured selection lifted gain over the frozen rank in all four conditions. The largest gain over the unrestricted fit was 13.95 points in the Solitaire action edit, with six of 16 draws reaching at least 80% on the protected assessment. The oracle for the actual nominated bank averaged below 80% in Bloom's objective edit and stationary Solitaire. This is an upper limit on their expected gain under uniform profiles. All 192 records reproduced exactly. [Matched protected evaluations](wide_transfer/irreversible-program-bank-development.csv)

## Expand the bank and test whether early review can prune it

On fresh draws 2309800–2309815, use the same 32 fitting resets and nominate either three or six programs. Spend both 16-reset review blocks on the original three, spend both on six, or review six in the first block and retain three using those observed returns. Each arm spends 9,664 fitting and review interactions. Final program selection uses all relevant review returns and the measured policies use fresh assessment contexts. [Staged comparison](wide_transfer/irreversible_staged_bank_development.py)

| Disclosed law | Keep three | Keep six | Review six then retain three | Oracle for three | Oracle for six |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bloom stationary | 71.66% | 69.12% | 68.89% | 76.93% | 83.64% |
| Bloom objective | 74.01% | 70.84% | 71.84% | 80.34% | 84.82% |
| Solitaire stationary | 74.22% | 71.15% | 72.07% | 76.33% | 78.24% |
| Solitaire action meanings | 80.35% | 74.21% | 78.16% | 82.18% | 90.02% |

The wider bank improved the available oracle in every condition. The fixed three-program review earned the largest measured gain in each. After the Solitaire action edit it reached 80% on eight of 16 protected assessments, compared with three for six programs and five for staged pruning. The current budget resolves useful contrasts within a small bank and leaves a substantial selection gap as the bank grows. All 192 records independently reproduced. [Matched staged outcomes](wide_transfer/irreversible-staged-bank-development.csv)
