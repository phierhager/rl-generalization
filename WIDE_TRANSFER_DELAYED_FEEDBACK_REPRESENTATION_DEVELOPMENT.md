# Identify action delay before fitting terminal returns

A current reading can mix a fresh exogenous cue with a delayed record of the controlled state. In such a task, the same observation can require different actions depending on commands that have already been issued. The learner compares finite candidate delays by predicting the next public reading on separate calibration episodes. It treats the most likely successor for each supported reading and command as a map. After choosing a delay, it applies these maps in order for actions that the current reading has yet to reflect. A terminal-return fit uses the resulting state estimates and the randomized commands from complete protected episodes. The learner sees only command, observation and payout histories. [Fixed-law comparison](wide_transfer/delayed_feedback_representation_development.py)

With 64 fitting and 16 calibration episodes, the lagged-feedback learner selected the two-step delay in all four ordinary laws that use it and the three-step delay on every observation-edit draw. The independent controller reached 98.16%–98.46% of oracle gain across those laws, compared with 31.79%–34.88% with the current reading alone. The same delay selection chose zero in concurrent fault isolation and refractory telegraph control on all 120 draws.

On a fresh cohort, 16 fitting and eight calibration episodes still recovered the correct delay in all 60 lagged-feedback draws. The independent gains ranged from 77.27% to 94.46%. Giving each command the same chance at the start of an episode and holding it fixed made all candidate delays have the same prediction score after the warm-up. This control selected zero in all 60 draws and reached 32.15%–34.61% gain. These comparisons separate the interventions needed to identify the delay from the evidence needed to estimate a useful terminal-return direction.

## Full admission and recovery on fresh draws

The live delay route uses 32 randomized fitting and eight independent calibration episodes, followed by a fresh gain screen. It requires a positive predictive margin over the next delay and at least 60% modal prediction accuracy. Suitable public histories trigger the fit behind the existing program and reply candidates. Any proposal still needs the existing independent gain and pressure audit. [Live development](wide_transfer/delayed_feedback_live_development.py)

| Lagged-feedback law | Reference final gain | Delay-aware early gain | Delay-aware final gain |
| --- | ---: | ---: | ---: |
| Stationary | 23.43% | 92.04% | 92.04% |
| Dynamics | 24.89% | 92.01% | 92.01% |
| Objective | 22.40% | 0.00% | 93.24% |
| Observation | 22.82% | 0.00% | 93.16% |
| Action semantics | 20.98% | 0.00% | 93.45% |

The new route made no nominations in either of the other disclosed families. Every adverse primary condition had zero final active controllers. One misdirected telegraph draw had a raw operating loss in both arms. No arm recorded a paid loss or scope failure. The three difficult lagged-feedback edits needed a median 15,816.5 interactions to recertify. These 12-draw live comparisons measure disclosed development behavior. They provide point gains and observed losses.

Independent executions reproduced 360 rows for the main representation comparison, 360 rows at the smaller budget, 120 rows in the constant-command control, and 504 rows in the live comparison. The respective SHA-256 digests are `0fe0649a349fd98ce298cd218a1ab63504623a8556d3ef558a57b9702288f26f`, `6ca88d616f07fe6c6a388cdd07d9d211aa0faf6962fd76555219ff35feae51a4`, `3e0dea33dbb992d04ddf4c526d1f847ce632cbdc24a1654386dfe35b10a38356`, and `3da14dc6739a8cd12fd2bf2a93a49ee5d68849065800876b2f64c86212e1c4ce`. The draw ranges are 2261200–2261211, 2261300–2261311 for both budget arms, and 2261400–2261411 for live operation.

## Use payoff comparisons to resolve compatible state assignments

After a change, several mappings of the archived readout can preserve every checked modal command transition. The repair tests the possible policy assignments one connected state group at a time, compares full returns, and screens the selected composition before its independent audit. A third arm also checks whether the active controller's entire observation alphabet disappeared during a complete authenticated operating pair. The graph-based shortcut proposed live repairs in 35 of 36 lagged-feedback draws after objective, observation and action edits. [Graph reassignment and structural watch](wide_transfer/delayed_feedback_graph_repair_development.py)

| Lagged-feedback edit | Early gain with a fresh fit | With graph reassignment | With readout watch and reassignment | Final gain with both |
| --- | ---: | ---: | ---: | ---: |
| Objective | 7.75% | 15.57% | 15.57% | 93.65% |
| Observation | 7.72% | 15.52% | 46.71% | 93.42% |
| Action semantics | 7.75% | 15.57% | 15.57% | 93.65% |

In the observation edit, the combined checks brought median recertification from 16,294.5 to 12,329 interactions. The graph route used independent outcome evidence after identifying the compatible assignments. All 756 rows in this additional disclosed comparison matched an independent execution on draws 2261500–2261511, with SHA-256 `e5a26163f31469aa649d9ebd8c94e32e4a3eefa88b8427c59e5634ee8ba08ff6`.
