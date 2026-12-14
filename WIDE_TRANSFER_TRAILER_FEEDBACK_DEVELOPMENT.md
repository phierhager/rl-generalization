# Learning local feedback through irreversible capture

The held-out rooted learner proposed no rooted program for articulated reverse capture. Its inherited fallback earned at most 8.92% of oracle gain. This disclosed follow-up tests whether local motion coordinates and cue-specific capture objectives can be learned separately from protected transitions and terminal payouts. [Rooted-family result](WIDE_TRANSFER_ROOTED_ROLE_EXTERNAL_RESULTS.md)

The first 48 draws, including 16 controls, supported no reliable latch when every within-block command was counted. The environment ignores commands at its reset boundary. A second cohort counts command effects only after each reset readout and before the next boundary. Its 24 stationary, dynamics, and command-change draws all identified the same two-coordinate packing. All eight recoded observation draws supported the clock and latch, while the best fitted packing varied across draws. None of 16 matched manifold or hedge controls supplied a trailer clock. [First study records](wide_transfer/trailer-coordinate-development.csv) · [Interior-transition records](wide_transfer/trailer-coordinate-interior-development.csv) · [Motion fit](wide_transfer/trailer_coordinate_development.py)

| Law | Eight-step prediction error relative to persistence | Error relative to persistence when commands are omitted | Second control singular value, one step | Second control singular value, two steps |
| --- | ---: | ---: | ---: | ---: |
| Stationary | 0.38% | 98.09% | 0.00117 | 0.07571 |
| Dynamics | 0.71% | 90.11% | 0.00138 | 0.06162 |
| Commands | 0.37% | 94.61% | 0.00127 | 0.07553 |
| Observation | 49.46% | 49.44% | 0.01430 | 0.02014 |

The errors use separate held motion episodes and compare mean squared errors normalized in the fitted coordinates. The singular values describe the fitted command contrasts after one step and after propagating them through two steps. The unchanged public encoding supports a weakly driven coordinate that can be moved indirectly through the other coordinate. The observation edit needs a different decoder before this comparison can support a decision.

On a third cohort, preselect a feedback model only if its eight-step error falls below 10% of persistence. Form candidate capture goals along the indirectly driven coordinate and use four-step receding-horizon control to approach them. Use 64 protected resets to regress terminal gain on randomized goal assignments and 20 further resets to check prediction. Compare one shared capture goal with independent goals chosen by the initial cue. Apply the separate gain and pressure audits to both controllers. [Feedback and goal-credit evaluator](wide_transfer/trailer_feedback_development.py)

| Law | Verified motion draws / 16 | Pooled offered gain | Cue-specific offered gain | Cue-specific approvals / 16 |
| --- | ---: | ---: | ---: | ---: |
| Stationary | 16 | 40.81% | 92.31% | 16 |
| Dynamics | 16 | 40.02% | 91.25% | 16 |
| Objective | 16 | 37.15% | 91.50% | 16 |
| Observation | 0 | 0.00% | 0.00% | 0 |
| Commands | 16 | 41.21% | 91.54% | 16 |
| Aliased | 16 | 0.00% | 0.00% | 0 |
| Misdirected | 16 | 40.02% | 91.25% | 16 |

The cue-specific model lowered held terminal-credit mean squared error from 0.0315–0.0373 to 0.0058–0.0080 in the four ordinary laws with verified motion. Those policies used 21,060 fitting interactions and recorded zero raw losses in each independent ordinary assessment. The aliased fault caused a loss in every pressure audit and prevented release. The misdirected law kept every cue-specific policy active at fixed-law assessment. This experiment did not test repair after a live edit. All 224 feedback records reproduced byte for byte in a separate execution. [Matched feedback results](wide_transfer/trailer-feedback-development.csv)
