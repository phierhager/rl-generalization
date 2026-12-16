# Estimate state-dependent terminal credit before planning

Conditional action covariance uses induced covariance to estimate which commands would change a complete return. The signal includes continuation effects under the exploratory policy. This comparison fits state-dependent credit and local action credit jointly from only the total payoff. It tests whether that added structure helps decisions and whether forecasting one or two steps through public dynamics adds useful evidence. [Conditional covariance study](OFFLINE_PREDICTABLE_TERMINAL_CREDIT.md)

On each of 16 fresh draws per condition, collect 24 or 48 ordinary protected randomized trajectories. Use the same discovered public representation and actions in every arm. Regress terminal payoff on the sum of state features and the sum of centered state-action features. Freeze this reward fit. The first additive arm picks the action with the largest fitted local gain. The two planning arms add one or two future contributions using separate ridge forecasts of each command's next public features. Clip the predicted feature coordinates to their observed ranges. Evaluate each frozen policy independently on the same 24 assessment contexts. Measure validation error on 16 separate randomized trajectories. Draws 2308120–2308135 cover the three edits in both disclosed numerical families. [Implementation](wide_transfer/additive_return_transition_development.py)

| Disclosed law, 48 fitting resets | Conditional score | Additive local reward | One step | Two steps |
| --- | ---: | ---: | ---: | ---: |
| Freeze–thaw dynamics | 61.76% | 71.14% | 69.85% | 74.66% |
| Freeze–thaw objective | 67.62% | 74.56% | 76.14% | 75.20% |
| Freeze–thaw observations | 56.56% | 56.99% | 61.84% | 64.95% |
| Delta-sigma dynamics | 65.25% | 72.84% | 65.78% | 71.35% |
| Delta-sigma objective | 87.98% | 93.19% | 92.59% | 92.81% |
| Delta-sigma observations | 74.90% | 80.99% | 79.49% | 80.67% |

The additive local reward lifted gain by at least five points in five of six conditions at 48 resets. With 24 resets, two-step lookahead lifted freeze–thaw dynamics from 50.47% to 65.71%, while the additive local reward led delta-sigma objective at 93.17%, compared with 88.13% after two forecast steps. Only the two delta-sigma conditions in the table exceeded 80% of oracle gain. These are fixed-law protected evaluations. All 768 records reproduced byte for byte and contained zero raw assessment losses. [Full matched records](wide_transfer/additive-return-transition-development.csv)

## Predict which evaluated policies will disappoint

Evaluate the frozen additive reward model on the actual independently observed policy paths. Its overestimate is the gap between their predicted and measured payout, divided by the oracle improvement interval. Measure exact public observation-command requests absent from fitting. Also measure the ridge radius of the candidate's mean trajectory-feature displacement from the logger. Multiply that radius by randomized validation RMSE and divide by the positive predicted gain, with a minimum denominator of 0.05 in oracle-normalized units. This tests whether a model-based uncertainty-to-advantage ratio tracks performance once its target occupancy is observed.

| Diagnostic AUC | Freeze–thaw optimism over five points | Delta-sigma optimism over five points | Freeze–thaw gain below 80% | Delta-sigma gain below 80% |
| --- | ---: | ---: | ---: | ---: |
| Unseen request share | 0.697 | 0.720 | 0.729 | 0.757 |
| Directional uncertainty-to-advantage ratio | 0.640 | 0.600 | 0.905 | 0.570 |

The directional ratio captured the 80% shortfall in freeze–thaw, and its ordering was much weaker in delta-sigma. Exact coverage ordered optimism better in both samples. Its mean unseen request share differed substantially between families, 59.05% in freeze–thaw and 9.25% in delta-sigma. These diagnostics use true occupancy from evaluation, so even that ranking requires observation of the complete candidate paths. A deployable offline certificate would need to bound those occupancy and reward errors from available evidence. [Path and fit records](wide_transfer/additive-return-transition-development.csv)

## Check what the state term contributes

On fresh draws 2308190–2308205, fit an action-only episode ridge, the full additive fit, and a placebo that randomly reassigns complete state summaries across the fitting episodes. The placebo keeps each state feature's values and each action summary's associated payout. Each controller is then scored on the same independent protected contexts. All 384 arm records reproduced byte for byte. [Implementation](wide_transfer/additive_state_credit_placebo_development.py) · [Matched controls](wide_transfer/additive-state-credit-placebo-development.csv)

| Disclosed law, 48 fitting resets | Action-only ridge | Shuffled states | Aligned states |
| --- | ---: | ---: | ---: |
| Freeze–thaw dynamics | 73.05% | 69.81% | 69.43% |
| Freeze–thaw objective | 72.22% | 66.10% | 78.03% |
| Delta-sigma dynamics | 70.95% | 69.76% | 70.66% |
| Delta-sigma objective | 92.53% | 92.54% | 94.04% |

Under freeze–thaw dynamics, recording actual state visits reduced mean validation error from 0.0005670 to 0.0004093, while the chosen policy earned 3.62 fewer oracle points. Under its objective edit, mean error fell from 0.0005021 to 0.0003299 and the policy gained 5.81 oracle points. The return fit helps estimate useful decisions in some edits. Controlled candidate outcomes are still needed to make the same inference across laws.

## Keep the live screen and admission budget fixed

Offer either the original numeric controller, the local additive controller, or the two-step plan in the same numeric candidate slot. Each arm uses the original protected fitting and screen budgets, and approved routes still pass the same independent pressure and gain checks. This comparison used fresh draws 2308160–2308175 in the disclosed freeze–thaw, delta-sigma and buoyancy cases. All 678 arm records reproduced exactly, including all six zero-spend refusal records. No raw operating, paid or scope losses occurred in this development cohort. [Live implementation](wide_transfer/live_additive_terminal_dynamics_development.py) · [Matched live replays](wide_transfer/live-additive-terminal-dynamics-development.csv)

| Disclosed edit | Original early | Additive early | Original final | Additive final | Two-step final |
| --- | ---: | ---: | ---: | ---: | ---: |
| Freeze–thaw dynamics | 69.60% | 67.48% | 69.60% | 67.48% | 67.71% |
| Freeze–thaw objective | 13.97% | 23.33% | 46.27% | 45.12% | 49.74% |
| Freeze–thaw observations | 24.48% | 25.29% | 44.26% | 45.25% | 44.84% |
| Delta-sigma dynamics | 67.33% | 66.27% | 67.33% | 66.27% | 68.34% |
| Delta-sigma objective | 25.13% | 59.01% | 72.65% | 80.28% | 66.17% |
| Delta-sigma observations | 20.24% | 15.06% | 52.70% | 61.17% | 58.67% |
| Buoyancy objective | 42.24% | 37.65% | 42.24% | 37.65% | 41.66% |
| Buoyancy observations | 0% | 0% | 0% | 0% | 0% |

In delta-sigma's objective law, the additive arm finished with 12 earlier checked controllers carried across the edit and four fresh numeric repairs. The original finished with four carried controllers and ten fresh repairs. Cumulative gain rose from 50.83% to 69.42%. In the observation edit, every final numeric controller was freshly checked in 16 of 16 additive histories and 15 of 16 original histories. The direct fit improved final gain in both edits through different mechanisms. Freeze–thaw stationary final gain fell 3.76 points under the additive fit. The result supports a conditional offer within the current evidence budget and leaves first-assessment transfer and harm precision open. [Stage evidence](wide_transfer/live-additive-terminal-dynamics-development.csv)

## Apply the same comparison to four disclosed mechanisms

Run the fixed-law comparison with the same representation discovery, candidate fits and reset budgets on four previously disclosed physical mechanisms. Each dynamics and observation law uses 12 fresh draws, 2308300–2308311. The table includes every condition at 48 fitting resets. The coverage column counts draws where all four arms had the representation and fit required for a protected assessment. [Implementation](wide_transfer/additive_credit_across_disclosed_development.py)

| Disclosed law | Fitted | Conditional score | Additive local reward | One step | Two steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conveyor dynamics | 12/12 | 69.83% | 72.85% | 73.13% | 73.83% |
| Conveyor observations | 0/12 | — | — | — | — |
| Optical trap dynamics | 12/12 | 59.38% | 56.94% | 58.20% | 60.35% |
| Optical trap observations | 0/12 | — | — | — | — |
| Fermenter dynamics | 12/12 | 70.75% | 76.23% | 72.62% | 74.41% |
| Fermenter observations | 12/12 | 66.63% | 68.99% | 66.47% | 69.23% |
| First passage dynamics | 0/12 | — | — | — | — |
| First passage observations | 0/12 | — | — | — | — |

At 48 resets the additive controller improved on the original by at least five points only in fermenter dynamics. At 24 resets it lost 9.22 points in optical trap dynamics. Half the conditions lacked a usable public representation at either budget, so a better credit estimate cannot help those cases through the current candidate path. All 768 arm records reproduced byte for byte. The 384 assessed arm records had no raw assessment losses. [Matched records](wide_transfer/additive-credit-across-disclosed-development.csv)

## Review the candidate's return direction

Two reward models can match every logged prediction yet put the same frozen policy on opposite sides of the 80% target. On four disclosed families, four protected resets running the candidate shrank that ambiguity substantially more than four matched random resets. [Identification analysis](OFFLINE_TERMINAL_RETURN_IDENTIFICATION.md)
