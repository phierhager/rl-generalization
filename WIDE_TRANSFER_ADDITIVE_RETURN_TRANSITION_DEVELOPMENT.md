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
