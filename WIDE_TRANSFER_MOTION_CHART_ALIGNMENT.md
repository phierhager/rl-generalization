# Reuse a motion chart through its action responses

Two local charts can represent the same physical dynamics with different coordinates. A learned capture target can carry forward when an independently identified transformation preserves how controls move the state. Fit the map using protected calibration data and challenge it on action sequences that reach different parts of the state space. [Alignment implementation](wide_transfer/motion_chart_alignment.py)

Write each checked local model in row coordinates as \(x_{t+1}=x_t A+B_{u_t}\). A change of chart \(z=xP+k\) must preserve each relative impulse \((B_u-\overline B)A^h\), transformed by \(P\). Fit \(P\) on response horizons 0, 1 and 3 and check it at horizons 2, 4, 6 and 8. Estimate the translation from the affine drift. Require sufficient rank to identify both directions and require small relative discrepancies on the fitted impulses, withheld impulses and transition matrix. An independent exact calculation recovered all 160 generated changes of coordinates. These statements assume the learned charts contain the relevant local state. [Disclosed chart comparison](wide_transfer/motion_chart_alignment_development.py)

| Disclosed observation edit | Earlier chart evidence | Impulse alignment accepted / 16 | Alignment and held-command chart check accepted / 16 | Median paired state error relative to centered state magnitude |
| --- | --- | ---: | ---: | ---: |
| Rotating flow, observation only | Random commands | 16 | 6 | 92.44% |
| Rotating flow, observation only | Mixed commands | 16 | 16 | 5.04% |
| Rotating flow, joint dynamics and observation | Mixed commands | 0 | 0 | 59.62% |
| Slosh, observation only | Random commands | 15 | 12 | 4.16% |
| Slosh, observation only | Mixed commands | 15 | 15 | 4.19% |
| Slosh, joint dynamics and observation | Mixed commands | 15 | 15 | 17.60% |

Both earlier-chart designs used 36 fitting episodes. The mixed design replaced 18 random-command episodes with four-action holds. The current masked chart and its command-history checks were otherwise identical. Neither design used paired states to estimate correspondence. An independent matched set of held-command trajectories measures transfer error. The median error for rotating flow under the pure observation edit was 5.07% when a separate linear map received matched coordinates. The mixed method reached 5.04% from independent transition evidence. In a smoke example, random commands selected packing radix 127 for a process with radix 129. The fitted impulse responses agreed, while independent held commands exposed wrapping in the inferred coordinates.

The mixed chart check still admitted a flow map with 54.09% paired error and a slosh map with 77.11% error under pure observation edits. All trailer draws lacked a supported masked chart. The compound change in slosh left its learned impulse responses within the declared check tolerance. Coordinate alignment supplies a proposal for goal transfer. The residual tails and the compound slosh results require fresh policy-level evidence before release. The 192 disclosed records reproduced byte for byte in independent executions. [Uniform data](wide_transfer/motion-chart-alignment-uniform-dec14.csv) · [Mixed data](wide_transfer/motion-chart-alignment-mixed-dec14.csv)

## Rechecking transported goals

On fresh development draws, obtain a protected entry approval for the original capture policy. Fit the current masked chart on independent data. Map the archived requested target states only when the transition alignment passes. A candidate then needs six fresh returns meeting the inherited mean-gain requirement and the ordinary independent entry audit. Unresolved reuse falls back to fresh goal fitting. Both alternatives use the same capped interaction allowance. [Goal check](wide_transfer/motion_chart_goal.py) · [Development comparison](wide_transfer/motion_chart_goal_development.py)

| Disclosed law | Retained goals / 16 | Median goal interactions, fresh / transported | Fresh gain | Transported gain |
| --- | ---: | ---: | ---: | ---: |
| Rotating flow, observation only | 3 | 10,164 / 10,406 | 80.95% | 79.17% |
| Rotating flow, joint dynamics and observation | 0 | 10,164 / 10,164 | 78.60% | 78.60% |
| Slosh, observation only | 16 | 9,828 / 702 | 76.06% | 90.70% |
| Slosh, joint dynamics and observation | 16 | 9,828 / 702 | 76.34% | 90.84% |
| Trailer, both edits | 0 | Unresolved | 0.00% | 0.00% |

The same-law flow charts passed the structural transfer check in all 16 draws. Thirteen mapped goals failed fresh reuse, despite supported coordinate correspondence. All joint flow edits declined structural transport and followed the fresh path. In slosh, both charts retained enough decision structure for the independently checked actions despite a change in dynamics. All 192 records reproduced byte for byte, with zero raw losses in fresh assessments. These episodes apply the target regime from the first reset and exclude the time to detect a live edit. The comparisons leave time-to-recovery and simultaneous harm bounds open. [Goal results](wide_transfer/motion-chart-goal-transport-dec14.csv)
