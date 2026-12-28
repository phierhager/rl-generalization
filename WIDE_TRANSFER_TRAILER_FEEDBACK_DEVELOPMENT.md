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

## Recover the chart after observation recoding

Use the recurring cue values to nominate affine modular recodings in a bounded numerical class. Require the recoded cues to lie in a consecutive run and choose local motion coordinates by cross-validated four-step prediction. Evaluate eight-step prediction on the independent motion fold before fitting the cue goals. Compare with the original direct chart on the same 16 stationary and 16 recoded draws. [Modular chart search](wide_transfer/packed_motion_recoding.py) · [Paired fixed-law outcomes](wide_transfer/trailer-motion-recoding-development.csv)

The modular search recovered modulus 65521 and radix 121 in all 16 recoded draws. The cue-specific controller reached 92.50% offered gain and the pooled controller reached 42.26%. The direct decoder supplied no recoded policy. Both chart methods produced the same stationary results, including 93.15% offered gain for the cue-specific policy. No matched manifold or hedge control supplied a compatible frame. Independent assessment recorded zero ordinary raw losses. The 192 rows reproduced byte for byte.

## Rebuild the chart and recheck archived goals after a live edit

Compare cold reconstruction, archived goals, and archived goals with public clock monitoring and pressure renewal. Refit local dynamics after an alarm and test the retained goal assignments and their sign reversal on fresh outcomes. Reuse a goal only after an independent gain and pressure assessment. This controller uses a smaller chronological fitting budget than the fixed-law development. Test sixteen fresh draws per law with the same unannounced edit clocks. [Live service](wide_transfer/trailer_feedback_service.py) · [Paired evaluator](wide_transfer/trailer_feedback_live_development.py)

| Edit | Cold early gain | Archive early gain | Monitored early gain | Monitored final gain | Monitored fresh releases / 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dynamics | 85.80% | 85.80% | 85.80% | 85.80% | 0 |
| Objective | 0.00% | 27.95% | 54.31% | 83.49% | 16 |
| Observation | 0.00% | 28.17% | 62.27% | 88.99% | 16 |
| Commands | 0.00% | 28.58% | 50.47% | 85.77% | 16 |

The observation monitor raised a clock alarm on all 16 recoded draws. Twelve of the 16 renewed policies reused an archived goal. Mean successful recertification delay was 11,674 interactions under monitoring and 24,848 in the cold arm. Fifteen cold draws recertified. Monitored stationary gain was 88.66% with no recorded false alarms. All sixteen aliased draws withdrew before the early snapshot. All sixteen misdirected draws remained active with 85.80% final gain. The monitored arm recorded zero ordinary operating raw losses, paid losses or scope failures. All 448 live records reproduced byte for byte. [Paired live outcomes](wide_transfer/trailer-feedback-live-development.csv)
