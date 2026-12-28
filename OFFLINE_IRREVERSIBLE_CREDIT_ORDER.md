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

## Test uncertainty in the candidate's decision direction

For each profile, compare a proposed program outside the original three with the best reviewed program inside that bank. The directional score divides cross-fitted terminal prediction error times the ridge radius of that contrast by its estimated positive gain. The radius reflects both programs' feature summaries and the directions spanned by the played programs. Compare its ranking with exact program coverage and disagreement between two independent fitting folds. Estimate all scores from 32 protected fitting and 32 protected review resets. Evaluate actual program contrasts against the hidden simulator table. [Procedure](wide_transfer/irreversible_directional_bank_development.py)

| Disclosed family, predicted positive contrasts | Contrasts with lower true gain | Coverage AUC | Fold disagreement AUC | Directional uncertainty AUC |
| --- | ---: | ---: | ---: | ---: |
| Bloom filter | 70 / 181 | 0.508 | 0.540 | 0.616 |
| Solitaire | 31 / 160 | 0.613 | 0.438 | 0.629 |

The directional rule required predicted gain above its error radius. It accepted zero expansions in the 64 matched histories on fresh draws 2309840–2309855. The unrestricted six-program rule expanded on 276 profiles and lowered true gain on 86 of those profiles. Requiring both fitting folds to favor the extension reduced expansion to 93 profiles, with 24 lower-gain decisions. Neither extension rule recovered the measured gain of fitting directly within three programs in any of the four conditions. A risk score can order candidate failures somewhat better while remaining too conservative for a useful certified frontier. All 256 arm records and 3,072 candidate contrasts reproduced exactly. [Matched bank outcomes](wide_transfer/irreversible-directional-bank-development.csv) · [Candidate-level uncertainty and payoff](wide_transfer/irreversible-directional-candidates.csv)

Apply the same rule to fresh dictionary and Oh Hell draws, 2309860–2309875. Fit a monotone mapping from each score to the probability that a predicted-positive expansion gives lower true payoff. For each family, train that mapping on the other three families. This is a diagnostic of profile-level decision error in disclosed tasks. [Calibration procedure](wide_transfer/irreversible_directional_calibration.py)

| Left-out family | Positive predictions | Observed lower payoff | Mean directional probability | Directional AUC |
| --- | ---: | ---: | ---: | ---: |
| Bloom filter | 181 | 38.67% | 12.25% | 0.616 |
| Solitaire | 160 | 19.38% | 23.49% | 0.629 |
| Dictionary | 13 | 0% | 21.48% | — |
| Oh Hell | 243 | 13.58% | 32.09% | 0.643 |

Directional uncertainty gave the highest AUC of the tested scores in the three families with both outcomes. It had worse Brier error than the constant calibration baseline in Bloom and Oh Hell. Every tested mapping, including the directional one, offered zero expansions at the nominal 5% candidate-error threshold. The ranking reproduced across these tests. Absolute risk calibration and a nonzero reliable frontier remain unresolved. [Calibration records](wide_transfer/irreversible-directional-calibration.csv) · [Additional matched policies](wide_transfer/irreversible-directional-bank-additional.csv) · [Additional candidate outcomes](wide_transfer/irreversible-directional-candidates-additional.csv)

## Allocate reviews to the uncertain program differences

Keep the same three nominated programs. For each protected reset, forecast which assignment of those programs to the public profiles would most reduce estimated variance in the return contrasts from the provisional choices. Update the design with the profiles actually observed. Every fourth reset uses the same random assignment as the control. Both arms use the same number of interactions and the same final return model and assessment procedure. Test 12 fresh draws per law, 2309890–2309901, in the same four disclosed families. [Sequential review design](wide_transfer/irreversible_review_design_development.py)

| Disclosed law | Gain with 16 random reviews | Gain with 16 directed reviews | Gain with 32 random reviews | Gain with 32 directed reviews |
| --- | ---: | ---: | ---: | ---: |
| Bloom stationary | 69.77% | 70.89% | 75.86% | 74.88% |
| Bloom objective | 70.32% | 73.23% | 74.91% | 75.41% |
| Solitaire stationary | 70.51% | 72.12% | 75.04% | 75.18% |
| Solitaire action meanings | 72.31% | 73.82% | 76.76% | 76.68% |
| Dictionary stationary | 26.20% | 27.69% | 30.78% | 32.32% |
| Dictionary objective | 30.22% | 30.58% | 31.84% | 31.63% |
| Oh Hell stationary | 65.13% | 70.55% | 80.15% | 82.48% |
| Oh Hell action meanings | 65.58% | 67.78% | 74.85% | 74.61% |

Eight directed reviews reduced estimated contrast variance below that of 16 random reviews in every condition. At 16 reviews the directed arm gained 0.36 to 5.42 points across the eight conditions. At 32 reviews, four conditions favored each arm. The acquisition rule improved early use of terminal evidence, while its gain uplift became less consistent as more evidence arrived. All 576 records independently reproduced. [Matched outcomes and contrast variance](wide_transfer/irreversible-review-design-development.csv)
