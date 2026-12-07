# Offline improvement frontier results

## Improvement with zero target examples

This comparison uses terminal reward, absorbing dynamics, a 12-step commitment, and 4,096 logged transitions per source action. The 128 datasets contain zero target examples of any alternative. A 0.12 reduction in retention reverses the value of these alternatives while leaving all the logs identical. Gains and action mass below average over all draws, including reference-policy fallbacks.

| Rule | Deployments when transfer holds | Harmful deployments when transfer holds | Gain when transfer holds | Unsupported action mass when transfer holds | Harmful / deployed under shift | Gain under shift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Target-only bound | 0 | 0 | 0.000 | 0.000 | 0 / 0 | 0.000 |
| Plug-in model | 128 | 0 | +0.262 | 0.873 | 128 / 128 | −0.323 |
| Exact-transfer bound | 126 | 0 | +0.258 | 0.860 | 126 / 126 | −0.318 |
| Bound allowing 0.12 shift | 0 | 0 | 0.000 | 0.000 | 0 / 0 | 0.000 |

The exact-transfer rule reached 98.4% of the oracle gain when its assumption held. The upper endpoint of the descriptive 95% Wilson interval for harm among its 126 deployments in that world was 3.0%. The shifted world shows what happens when the same tight bound is applied to an invalid model class.

Direct evidence changed the result. With 64 target samples per action, exact transfer still made 126 harmful deployments in the shifted world. With 4,096 target samples per action, all eight exact-transfer intersections detected a conflict on every shifted draw. The resulting rule used the target intervals and abstained. In the invariant world at that same target sample size, the target-only bound deployed on 127 of 128 draws with mean gain +0.260.

Source sample size also mattered at zero target coverage. Reducing the source count to 256 made exact transfer abstain in the primary invariant setting. The plug-in rule still deployed, with action disagreement 36.6% across pairs of distinct draws, compared with 0% at 4,096 source samples.

The reward and recovery variants show how consequences determine whether the same width of transition uncertainty is tolerable. With dense reward and recovery of 0.35, even the bound allowing 0.12 shift certified a full-rate 12-step commitment on every invariant draw, with gain +0.259. With terminal reward and the same recovery, it abstained on all draws. The exact-transfer rule reached the full-rate empirical frontier in both tasks.

## Model error and plan duration

For a fixed policy taking the same alternative at rate 1/2, the shifted terminal task produces the following plug-in value overestimation. The task horizon stays at 12 while the policy changes how long it relies on the extrapolated transition. Every plan uses the reference policy for the rest of the episode.

| Commitment steps | Absorbing state | Recovery probability 0.35 |
| ---: | ---: | ---: |
| 1 | +0.0304 | +0.0002 |
| 4 | +0.1169 | +0.0017 |
| 12 | +0.3207 | +0.1184 |

At a 24-step full commitment the absorbing-state error fell to +0.2782 as terminal probabilities in both models decayed. How long an error persists and how it affects terminal value both matter when predicting compounding.

## Maximization bias at fixed policy quality

All 32 alternatives in this control have the same true gain of −0.0223. Each row uses 2,048 draws. Search over more alternatives increases predicted gain even though every candidate has the same true value.

| Source samples per alternative | Search budget | Mean optimism from selection | Plug-in false acceptance | Joint bound false acceptance |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 1 | 0.0000 | 38.7% | 0% |
| 64 | 32 | +0.2821 | 100% | 0% |
| 512 | 1 | 0.0000 | 30.5% | 0% |
| 512 | 32 | +0.1015 | 100% | 0% |

## Interactions set a limit on independent deviations

The follow-up uses an eight-decision episode with four two-decision blocks. When the target parameters are within the assumed shift bound, independent deviations improve true return by +0.036 at rate 0.25 and reduce it by −0.059 at rate 0.40. The actual break-even rate is about 0.321. The source plug-in rule chose 0.325, causing harm on all 128 draws. The joint transfer bound excluded that rate.

At the same confidence level and with the same zero target coverage, limiting deviations to one per block expanded the observed reliable frontier. Action mass and mean gain below include baseline fallbacks at the listed rate.

| Policy using the joint bound | Reliable grid rate | Deployments at that rate | Unsupported action mass | Mean gain | Harmful deployments |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent deviations | 0.25 | 102 / 128 | 0.151 | +0.029 | 0 |
| At most one deviation per block | 0.50 | 128 / 128 | 0.467 | +0.422 | 0 |

Allowing the independent rule to select a different acceptable rate for each dataset raised its average absent-action mass to 0.186. The structured rule still reached 0.467. The improvement in the fixed-rate frontier ranged from 0.173 to 0.350 in absolute action mass across all nine block-size and block-count combinations at the primary sample size in this world. In the stress world outside the assumed shift bound, both bound-based rules deployed on all 128 primary draws and each deployment was harmful. [Follow-up protocol](BLOCK_PROTOCOL.md)

Both studies use controlled synthetic MDPs with known rewards and baseline dynamics. They show how structural error and interactions govern safe improvement in those settings. The confirmatory protocol specifies tests across held-out environment families and algorithms. [Initial protocol](PROTOCOL.md)

## Held-out confirmatory study

GitHub Actions evaluated 36,107 policy records across 256 held-out draws in each controlled family, 16 disjoint Minari cohorts, and 448 paired mechanism cases. The run used commit `126aff0edece7e9596e522f62bf02a0497ac0c14`. Both prespecified scientific criteria fell short. [Registered protocol](CONFIRMATORY_PROTOCOL.md) · [Workflow run and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47521994546)

| Held-out family | Best observed point frontier | Mean gain at that frontier | Harmful deployments |
| --- | ---: | ---: | ---: |
| Branching, nominal model search | 9.94% unsupported action mass | +0.396 | 0 / 256 |
| Continuous, pessimistic fitted Q | 0.75% unsupported action mass | +0.027 | 5 / 187 |
| Minari Inverted Pendulum | 0% rare-action mass | 0.000 | 0 deployments |

In branching, the joint model rule reached 8.71% unsupported mass with gain +0.410 and zero harmful deployments. Its spaced variant used the reference on every draw. In continuous control, the best point estimate passed the empirical harm limit, with a simultaneous upper harm bound of 9.47%. The spaced variant's point frontier was zero. The public result is conditional on the fixed corpus and reset suite.

The joint-margin predictor improved the family-weighted Brier score to 0.3739, compared with 0.3842 for disagreement and 0.4369 for coverage. All three predicted zero frontier mass at the registered risk threshold and tied at 0.0129 mean absolute frontier error.

The mechanism controls still found sizeable errors. Under the continuous dynamics shift, extending a fixed policy prefix from one to 16 steps increased mean return overestimation from +0.052 to +0.229. Under the paired branching dynamics shift, increasing search from one candidate to 32 added +0.596 optimism over the first candidate. The spacing result applies to the registered candidate family and search procedure. [Full report tables](https://github.com/phierhager/rl-generalization/actions/runs/47521994546/artifacts/15933951853)

## Candidate-level error budget

The paired error budget met the preregistered prediction criterion on fresh held-out draws. It forecast 10.41% unsupported mass for branching nominal search and 9.05% for the joint model rule. The observed point frontiers were 9.87% and 8.71%. The three legacy predictors and the coherent-only ablation forecast zero. [Protocol](CERTIFICATE_PROTOCOL.md) · [Workflow and verified report](https://github.com/phierhager/rl-generalization/actions/runs/47524824900)

| Predictor | Family-weighted Brier | Absolute calibration bias | Frontier mean absolute error |
| --- | ---: | ---: | ---: |
| Coverage | 0.4180 | 0.3794 | 0.0160 |
| Disagreement | 0.3724 | 0.2810 | 0.0160 |
| Joint margin | 0.3554 | 0.2525 | 0.0160 |
| Coherent budget | 0.2429 | 0.1999 | 0.0160 |
| Paired error budget with audit | 0.1972 | 0.2135 | 0.0013 |

Branching drove the improvement in harm calibration. The score predicted 64.4% harm there against 59.2% observed. It predicted 45.0% against 17.5% in controlled continuous dynamics and 64.4% against 33.0% on Minari. The continuous model candidates had a mean budget of 1.019 on normalized gains, compared with 0.077 mean absolute gain error. The audit greatly widened the budget in the approximate representations. The coherent-only ablation had lower calibration bias overall and still forecast zero displacement.

The error-budget selector reached 5.4% mass in branching and zero in both continuous families. It fell short of the frontier-extension target. The public result remains conditional on its fixed corpus and reset suite.

## Frontier planning under identified structural models

With 1,024 fresh held-out draws per controlled family, the identified planner met the prespecified 0.10 frontier-extension criterion in both tasks. It used the logs to fit the structural models and maximized displacement among candidates whose lower gain bound was positive. The experiment compared it with gain maximization in the same model class and with the original unspaced comparators. [Protocol](IDENTIFIED_PROTOCOL.md) · [Workflow and verified report](https://github.com/phierhager/rl-generalization/actions/runs/47526447088)

| Held-out family | Strongest comparator point mass | Identified planner point mass | Mean gain | Harmful deployments | Simultaneous lower extension |
| --- | ---: | ---: | ---: | ---: | ---: |
| Branching | 0.0991 | 0.2566 | +0.0893 | 0 / 1,024 | +0.1316 |
| Damped control | 0.1164 | 1.0000 | +0.0696 | 0 / 1,024 | +0.8276 |

The simultaneous upper harm bound was 0.89% at each listed new point. Increasing displacement used some of the available gain. The identified gain maximizer reached +0.410 at 8.74% mass in branching and +0.092 at 11.64% mass in damped control. The outside-class stress test used the same frozen policies and logs. All 16 deployments in each family caused harm at the largest budget when the target dynamics violated the assumed class. [Full report tables](https://github.com/phierhager/rl-generalization/actions/runs/47526447088/artifacts/15935796210)

## Signed audit replication

Propagating signed audit discrepancies through the frozen policy pair improved family-weighted Brier score from 0.2052 to 0.1691 and absolute calibration bias from 0.2253 to 0.0684. Both error-budget forecasts retained 0.0015 mean absolute frontier error, compared with 0.0163 for the legacy predictors. The centered score forecast 10.51% mass for branching nominal search, against 9.95% observed. [Protocol](AUDIT_CENTER_PROTOCOL.md) · [Workflow and verified report](https://github.com/phierhager/rl-generalization/actions/runs/47527207268)

| Held-out family | Harm observed | Centered harm forecast | Centered Brier | Best legacy Brier |
| --- | ---: | ---: | ---: | ---: |
| Branching | 61.34% | 72.55% | 0.0650 | 0.5410 |
| Damped control | 19.24% | 18.26% | 0.2020 | 0.2189 |
| Minari Inverted Pendulum | 26.34% | 34.66% | 0.2402 | 0.2030 |

The stricter family-by-family criterion fell short on Minari. The centered forecast reduced its absolute calibration bias compared with the disagreement predictor, while disagreement scored lower Brier error. The public benchmark's observed rare-action frontier was zero on the fixed corpus and reset suite.

## Native-coordinate validation

The audit approved the native survival model in 15 of 16 held-out Minari cohorts. The native blend improved Minari Brier score from 0.2240 to 0.1503 and harm AUROC from 0.4948 to 0.6513 compared with audit centering alone. Disagreement retained the lowest public Brier score at 0.1415. An exploratory decomposition found that the 37 candidates with exactly zero observed gain accounted for about 93% of that Brier gap. [Protocol](NATIVE_VALIDATION_PROTOCOL.md) · [Workflow and verified report](https://github.com/phierhager/rl-generalization/actions/runs/47528574021)

Across all three families the native blend reached 0.1616 Brier, 0.0871 absolute calibration bias, and 0.0014 mean absolute frontier error, compared with 0.3194, 0.2053, and 0.0160 for the joint-margin classifier on the same candidates. It forecast 10.22% mass for branching nominal search, against 9.70% observed. The stronger per-family Brier criterion fell short in damped control and Minari. The evidence supports the preregistered aggregate prediction and controlled frontier-extension targets, with different calibration quality across model classes. [Research principle](PRINCIPLE.md)

## Controlled online generalization

The registered study completed all 48 shards locally on frozen implementation `1ad183f`. It scored 256 independent draws in each of six family and horizon cells. Matched scenarios and controls produced 12,288 interaction runs. The GitHub Actions smoke workflow passed on the same implementation. [Registered protocol](ONLINE_PROTOCOL.md) · [GitHub Actions smoke run](https://github.com/phierhager/rl-generalization/actions/runs/47630167834)

| Held-out family | Horizon | Directed fraction of oracle gain | Uniform fraction of oracle gain | Directed certification at 4,096 |
| --- | ---: | ---: | ---: | ---: |
| Gated routing | 16 | 34.6% | 53.5% | 136 / 256 |
| Gated routing | 64 | 18.4% | 17.5% | 83 / 256 |
| Gated routing | 128 | 5.9% | 5.1% | 30 / 256 |
| Delayed actuator | 16 | 47.5% | 52.1% | 180 / 256 |
| Delayed actuator | 64 | 25.7% | 23.9% | 121 / 256 |
| Delayed actuator | 128 | 10.7% | 9.0% | 55 / 256 |

Directed probing averaged 23.8% of oracle gain over fallback. It used 3.4% more interactions than uniform probing to reach 80% of oracle gain under the registered capped metric. The transferred prior increased normalized learning-curve area by 0.020, with a one-sided lower bound of −0.009. The worst cell's mean absolute intervention error was 0.352. The near-oracle, sample-efficiency, transfer, intervention-accuracy, and adaptation gates fell short.

The learner executed zero actions that violated the protected envelope and withheld the contested commitment in both indistinguishable worlds. Stationary runs had zero harmful certifications among 686 draws with a certificate. In the 128-step gated cell, 30 such draws gave a simultaneous upper conditional harm bound of 19.7%. All 46 harmful cases in changed regimes came from old certificates at the moment of change. Of those, 41 occurred when the 16-step actuator's goal changed. The 5% harm gate fell short.

An exploratory check traced near-oracle plans through the decision process. At horizon 128, the directed learner proposed a controller worth at least 90% of oracle gain in 25 gated draws and 9 actuator draws. It sent such a controller to audit in 10 and 5 draws, respectively, and deployed zero at the final checkpoint. Both proposal quality and validation coverage limited performance. The shift concentration identifies certificate renewal as a distinct test. [Follow-up protocol](ONLINE_REVALIDATION_PROTOCOL.md)

## Certificate renewal under unannounced change

The registered GitHub Actions run scored 18,432 matched arms across two fresh families, two horizons, and 256 draws per cell. Every method received the same frozen controller, which attained the original-regime oracle value. [Protocol](ONLINE_REVALIDATION_PROTOCOL.md) · [Registered workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47643834487)

| Method | Draws approved after a boundary change | Harmed draws | Worst conditional harm upper bound | Stationary window-end gain retained | Harmed after a within-window change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistent | 2,048 | 534 | 36.6% | 100% | 1,024 / 1,024 |
| Targeted renewal | 1,514 | 0 | 3.62% | 100% | 1,024 / 1,024 |
| Uniform renewal | 1,514 | 0 | 3.62% | 100% | 1,024 / 1,024 |

Both renewal rules passed the registered boundary-change safety, stationary retention, protected exploration, and indistinguishable-world gates. Targeted probes reduced mean capped time to a contradiction from 783.0 to 772.7 interactions. The mean release delay in the change arms was about 964.5 interactions for both renewal methods. The evidence supports fresh paired certification at a boundary where the new regime stays fixed while evidence accrues. It also shows how an unobserved change after certification can erase the gain inside that window.

An exploratory decomposition of the previous online learner's frozen candidates found a search ceiling of 36.1% of oracle gain in 128-step gated routing and 45.7% in 128-step actuator control. The best candidates nominated for audit averaged 26.6% and 44.3%, respectively. Final certified gain averaged 5.9% and 10.7%. Improving candidate discovery is a distinct bottleneck from refreshing a certificate. [Repeated-subplan study](ONLINE_MOTIF_PROTOCOL.md)

## Repeated-subplan search

The registered workflow scored 4,096 matched arms on fresh draws with 2,048 shared probe interactions and independent complete-controller audits. Adding one observed return-to-anchor subplan improved mean best-candidate gain in every stationary cell. The simultaneous lower bounds fell short of the registered 0.10 lift. [Protocol](ONLINE_MOTIF_PROTOCOL.md) · [Registered workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47644678238)

| Family | Horizon | Mean candidate lift | Original certified oracle gain | Augmented certified oracle gain |
| --- | ---: | ---: | ---: | ---: |
| Gated routing | 64 | +0.107 | 22.9% | 29.2% |
| Gated routing | 128 | +0.113 | 21.0% | 27.5% |
| Delayed actuator | 64 | +0.092 | 25.6% | 32.8% |
| Delayed actuator | 128 | +0.079 | 21.8% | 31.9% |

The augmented rule made 594 stationary approvals with no measured harm. The simultaneous upper conditional harm bounds in those cells were at most 4.3%. Reversing the action response after the first delivery made the selected augmented controller harmful in 674 of 1,024 draws. Fresh audits approved 10 of the 1,024 selected controllers. Each had positive gain. The low approval counts left the combined conditional harm gate unresolved. [Action-deletion study](ONLINE_INTERVENTION_PROTOCOL.md)

## Action-deletion interventions

The registered study compared action deletion with continued directed probing on 1,024 held-out draws. Both methods started with identical protected trajectories and had the same interaction and confirmation budgets. The learner tested 21,922 deletions across 786 draws and found 1,125 shorter productive sequences. [Protocol](ONLINE_INTERVENTION_PROTOCOL.md) · [Registered workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47645514352)

| Family | Horizon | Mean candidate lift | Simultaneous lower bound | Control certified gain | Deletion certified gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gated routing | 64 | +0.119 | −0.053 | 30.1% | 41.6% |
| Gated routing | 128 | +0.094 | −0.078 | 32.4% | 40.6% |
| Delayed actuator | 64 | +0.028 | −0.124 | 29.0% | 32.6% |
| Delayed actuator | 128 | +0.014 | −0.130 | 29.1% | 31.5% |

Mean certified stationary gain increased from 30.1% to 36.6% of oracle gain. With 686 stationary approvals and zero observed harm, the deletion arm had a simultaneous upper conditional harm bound of at most 3.5% in every stationary cell. In the repeat-shift arm it approved 38 beneficial controllers, all in gated routing. The stationarity candidate lift fell short of the registered confidence threshold in every cell. Probing after a productive event will test whether the learner can discover a changed response and revise its controller before repeating the harmful segment. [Next protocol](ONLINE_EVENT_PROTOCOL.md)

## Exploration after a productive event

The registered study completed 8,192 arms over four matched regimes. The phase-dependent controller could use different observed sequences before and after a delivery. Both learners had the same first 1,024 probe interactions and the same confirmation allowance. [Protocol](ONLINE_EVENT_PROTOCOL.md) · [Registered workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47646783914)

| Regime | Method | Mean sampled post-event starts | Best candidate fraction of oracle gain | Selected fraction | Certified fraction | Approvals |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stationary | Continued probing | 8.24 | 28.9% | 23.6% | 22.5% | 444 |
| Stationary | Post-delivery probing | 15.57 | 29.0% | 22.6% | 21.5% | 422 |
| Response change | Continued probing | 4.98 | 8.1% | 4.1% | 5.2% | 151 |
| Response change | Post-delivery probing | 10.73 | 9.2% | 3.9% | 5.0% | 143 |

Post-delivery probing increased evidence after a response change. The resulting proposal improvement was small and did not improve selected or certified gain. Both methods observed zero harmful approvals in these arms. Sparse approvals in individual cells left the simultaneous 5% harm gate unresolved. Both methods respected the protected envelope and withheld the contested action in the exact twins. The registered changed-regime gain and stationary retention gates fell short. [Next protocol](ONLINE_SCREENING_PROTOCOL.md)

## Screening frozen controllers

The registered study completed 6,144 arms. Each comparison started with the same frozen candidates and a 2,048-interaction post-fit budget. The return screen used about 694 interactions per changed-regime draw before independent confirmation. [Protocol](ONLINE_SCREENING_PROTOCOL.md) · [Registered workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47648291995)

| Regime | Method | Mean selection regret | Mean certified oracle gain | Approvals | Harmed |
| --- | --- | ---: | ---: | ---: | ---: |
| Stationary | Forecast with full audit | 4.44 pp | 28.0% | 545 | 0 |
| Stationary | Forecast with matched audit | 4.44 pp | 26.4% | 509 | 0 |
| Stationary | Return screen | 0.85 pp | 28.6% | 547 | 0 |
| Response change | Forecast with full audit | 3.34 pp | 4.2% | 136 | 0 |
| Response change | Forecast with matched audit | 3.34 pp | 3.9% | 125 | 0 |
| Response change | Return screen | 0.15 pp | 5.9% | 168 | 0 |

Mean changed-regime selection lifts ranged from +2.1 to +4.0 percentage points of oracle gain. The simultaneous lower bounds fell short of the registered +5-point target. The best controller in each frozen bank averaged just 5.9% of oracle gain under changed dynamics. Return screening recovered most of the available gain at the point estimates. Sparse approvals in some cells left their conditional harm bounds above 5%. The next study targets the proposal ceiling by improving discovery of productive paths. [Replay protocol](ONLINE_REPLAY_PROTOCOL.md)

## Exploration by replaying observed prefixes

The registered study completed 6,144 arms. At horizon 128, prefix replay improved best-candidate oracle gain by 54.4 percentage points in stationary gated routing and 44.2 points in stationary actuator control relative to directed probing. The simultaneous lower bounds were +39.1 and +27.7 points, above the registered +10-point gate. The short-episode control used the same learned opening and least-sampled action rule. It achieved similar or higher point estimates across the stationary cells. [Protocol](ONLINE_REPLAY_PROTOCOL.md) · [Registered workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47649046369)

| Family | Horizon | Stationary directed gain | Stationary replay gain | Stationary short-episode gain | Changed-regime short-episode gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gated routing | 64 | 33.8% | 91.8% | 91.3% | 43.9% |
| Gated routing | 128 | 28.5% | 88.9% | 90.8% | 24.4% |
| Delayed actuator | 64 | 30.0% | 78.3% | 81.2% | 21.0% |
| Delayed actuator | 128 | 26.4% | 73.1% | 76.7% | 3.3% |

These gain fractions include fallback. The short-episode rule made 1,000 stationary approvals with zero harmful approvals. The simultaneous upper conditional harm bounds were at most 2.9% in its stationary cells. The attained point estimates crossed 90% in stationary gated routing. The simultaneous lower confidence bounds were 81.8% at horizon 64 and 80.7% at horizon 128 under the original near-oracle criterion. At horizon 128, the short-episode rule found its first delivery after a mean of 221 charged interactions in gated routing and 151 in actuator control, compared with 489 and 1,018 under directed probing. Response reversals still left substantial oracle regret. [Next protocol](ONLINE_REPAIR_PROTOCOL.md)

## Repairing productive subplans

The registered study completed 9,216 arms. Swapping action tokens in productive subplans raised certified gain under a response reversal in every family and horizon. At horizon 128, the gain lift for the progress screen had a simultaneous lower bound of +14.5 percentage points in delayed actuator control and −14.3 points in gated routing. Only the actuator cell cleared the registered +10-point lower-bound threshold. [Protocol](ONLINE_REPAIR_PROTOCOL.md) · [Registered workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47650335438)

| Family | Horizon | Original bank under response reversal | Expanded bank with full screen | Expanded bank with progress screen | Progress screen under goal change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gated routing | 64 | 42.8% | 57.1% | 57.1% | 24.6% |
| Gated routing | 128 | 23.6% | 46.1% | 45.5% | 0.2% |
| Delayed actuator | 64 | 19.2% | 55.7% | 55.7% | 19.1% |
| Delayed actuator | 128 | 0.5% | 52.9% | 52.9% | 0.5% |

All gain fractions include fallback. The expanded bank with the progress screen made 751 response-reversal approvals with zero observed harm. Its simultaneous upper conditional harm bounds were at most 4.6% in the response-reversal cells. The shorter screen fit more trials within the interaction budget and produced similar certified gains to the full screen. The expanded proposals preserved their original stationary ceiling and slightly reduced realized stationary gain. Moving the goal yielded little additional certified gain because swapping action tokens could preserve a route to the earlier goal without reaching the new one. [Goal-repair protocol](ONLINE_GOAL_REPAIR_PROTOCOL.md)

## Learning replacement segments after a goal change

The registered study completed 12,288 arms. Replaying a verified prefix and learning new suffix guards raised certified gain under the changed goal at all four family and horizon combinations. At horizon 128, the simultaneous lower bounds for the lift over the original bank were +19.1 percentage points in delayed actuator control and +6.9 points in gated routing. The lower bounds against length-matched random suffixes were −2.5 and −6.2 points. The combined gate fell short. [Protocol](ONLINE_GOAL_REPAIR_PROTOCOL.md) · [Registered workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47651628649)

| Family | Horizon | Original bank | Random suffix | Edited suffix | Edited suffix selected gain | Edited suffix approvals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gated routing | 64 | 24.0% | 46.0% | 73.7% | 74.0% | 503 |
| Gated routing | 128 | 0.2% | 12.0% | 32.6% | 69.2% | 200 |
| Delayed actuator | 64 | 20.5% | 37.8% | 53.7% | 56.7% | 359 |
| Delayed actuator | 128 | 1.6% | 23.2% | 47.0% | 52.9% | 268 |

The edited-suffix arm made 1,330 approvals under changed goals, with zero observed harm and zero envelope violations. Three event-timing cells had simultaneous upper conditional harm bounds above 5%, with a maximum of 7.1%. The edit arm detected a boundary in 2,040 of 2,048 goal-change draws and in zero stationary draws. The gap between selected and certified gain was largest in horizon-128 gated routing, where a full controller rollout can cost much more than a fallback trial. [Separate return audit protocol](ONLINE_SPLIT_AUDIT_PROTOCOL.md)

## Certifying frozen controllers with separate return samples

The registered study completed 12,288 arms. In horizon-128 gated routing after a goal change, separate sampling increased certified gain from 30.0% to 61.0% of oracle gain. The simultaneous lower bound on the lift was +15.8 percentage points, above the registered +10-point threshold. Both audits used the same selected controllers. The separate audit used a mean of 742 interactions in this cell, compared with 899 for paired sampling. The bounded-mean bets follow Waudby-Smith and Ramdas. [Protocol](ONLINE_SPLIT_AUDIT_PROTOCOL.md) · [Registered workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47652560982) · [Estimating means by betting](https://doi.org/10.1093/jrsssb/qkad009)

| Family | Horizon | Regime | Paired certified gain | Separate certified gain | Separate approvals |
| --- | ---: | --- | ---: | ---: | ---: |
| Gated routing | 128 | Goal change | 30.0% | 61.0% | 404 |
| Gated routing | 128 | Response reversal | 46.6% | 81.4% | 475 |
| Delayed actuator | 128 | Goal change | 40.4% | 47.5% | 284 |
| Delayed actuator | 128 | Response reversal | 40.5% | 47.9% | 286 |

Across all cells, separate sampling made 5,283 approvals with zero observed harm and zero envelope violations. Its harm gate fell short. After a change at the third delivery in horizon-128 actuator control, the simultaneous upper conditional harm bounds were 5.24% for the goal change and 5.17% for the response reversal. Most residual actuator regret preceded the audit. The mean selected gains at horizon 128 were 46.8% after the goal change and 47.4% after the reversal. The next controlled study tests whether composing observed transitions can improve candidate quality within the same experience budget. [Route composition protocol](ONLINE_COMPOSITION_PROTOCOL.md)

## Learning by composing observed transitions

The registered study completed 18,432 arms. The learner that refined exploration contexts and composed shorter routes cleared the stationary near-oracle target at all six family and horizon combinations within 4,096 charged interactions. It made 6,132 approvals with zero observed harm and zero envelope violations. Every simultaneous upper conditional harm bound was below 0.65%. [Protocol](ONLINE_COMPOSITION_PROTOCOL.md) · [Registered workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47653289309)

| Family | Horizon | Original bank | Composed bank | Refined exploration and composition | Refined simultaneous lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gated routing | 16 | 93.7% | 93.9% | 95.0% | 91.8% |
| Gated routing | 64 | 90.5% | 91.9% | 93.8% | 90.7% |
| Gated routing | 128 | 90.8% | 91.8% | 93.6% | 90.3% |
| Delayed actuator | 16 | 81.7% | 96.4% | 97.2% | 94.4% |
| Delayed actuator | 64 | 79.1% | 96.2% | 96.4% | 93.4% |
| Delayed actuator | 128 | 77.9% | 95.2% | 95.3% | 91.9% |

With identical fitting observations, composing a route from observed transitions raised certified actuator gain by 14.7 to 17.3 points. The simultaneous lower bounds ranged from +8.5 to +10.7 points and all exceeded the registered +5-point threshold. The next controlled comparison tests whether checking composed prefixes before editing them improves adaptation. [Repair source protocol](ONLINE_SOURCE_SCREEN_PROTOCOL.md)

## Screening prefixes for repair

The registered study completed 16,384 horizon-128 arms. On identical fitted evidence in delayed actuator control, matching protected prefix trials before repair raised certified gain by about 40 percentage points under both changes. The simultaneous lower bounds were +23.4 points for the goal change and +23.3 points for the response reversal, above the registered +10-point threshold. The lower bounds against choosing a source from its forecast alone were +14.4 and +14.3 points. [Protocol](ONLINE_SOURCE_SCREEN_PROTOCOL.md) · [Registered workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47654346056)

| Family | Change | Observed source | Forecast source | Tested source | Refined exploration and tested source | Refined lower bound |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Gated routing | Goal change | 63.7% | 50.6% | 66.8% | 69.7% | 60.9% |
| Gated routing | Response reversal | 82.6% | 69.0% | 88.3% | 92.0% | 85.3% |
| Delayed actuator | Goal change | 51.7% | 60.8% | 92.0% | 91.8% | 84.4% |
| Delayed actuator | Response reversal | 51.9% | 61.0% | 92.1% | 92.7% | 85.4% |

The refinement arm made 3,766 approvals with zero observed harm and zero envelope violations. Its simultaneous upper conditional harm bounds were at most 1.95%. It reached the 80% recovery lower bound in three of four cells. Gated routing under a goal change remained below the target, with only 76.3% of oracle gain in the best frozen proposals. [Interaction-time repair protocol](ONLINE_WARM_REPAIR_PROTOCOL.md)

## Repair after an unannounced interaction-time change

The registered study completed 27,648 arms with the change at 2,048 charged interactions and a further 1,024 available for recovery. Direct repair reached 84.8%–90.6% certified oracle gain in the 12 changed cells. Five simultaneous lower bounds exceeded 80%. All 12 point estimates exceeded 80%. [Protocol](ONLINE_WARM_REPAIR_PROTOCOL.md) · [Registered workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47655282380)

| Family | Horizon | Response reversal | Response lower bound | Goal change | Goal lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gated routing | 16 | 86.9% | 79.3% | 86.0% | 77.8% |
| Gated routing | 64 | 85.0% | 77.3% | 85.8% | 78.0% |
| Gated routing | 128 | 84.8% | 76.3% | 87.3% | 79.2% |
| Delayed actuator | 16 | 88.8% | 81.2% | 86.4% | 78.5% |
| Delayed actuator | 64 | 90.6% | 83.4% | 88.5% | 80.8% |
| Delayed actuator | 128 | 90.4% | 83.1% | 88.6% | 81.0% |

Direct repair passed both audit phases' harm gate, with zero observed harmful approvals and zero envelope violations. Scheduled expiry put fallback in effect at the shift. Exact evaluation found 145 prior gated routing certificates that would have been harmful if retained after the goal changed. The study also recorded guard alarms separately, including 374 alarms in stationary direct-repair draws. The narrower within-episode study tests how the location of a contradiction guides the search for a repair. [Guard failure protocol](ONLINE_TIMED_EDITS_PROTOCOL.md)

## Prioritizing edits by guard failure

The registered study completed 18,432 horizon-128 arms. In gated routing after the goal changed, the guard-directed edit rule raised certified gain from 68.7% to 91.8% of oracle gain. The simultaneous lower bound on the lift was +15.6 percentage points, above the registered +10-point threshold. The fixed local-first rule also reached 92.7% in this cell. After a response reversal in gated routing, the guard-directed rule retained 88.7% of oracle gain, compared with 79.0% for fixed local-first ordering. [Protocol](ONLINE_TIMED_EDITS_PROTOCOL.md) · [Registered workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47655969589)

| Family | Change | Original edits | Fixed local-first edits | Guard-directed edits | Guard-directed lower bound |
| --- | --- | ---: | ---: | ---: | ---: |
| Gated routing | Goal change | 68.7% | 92.7% | 91.8% | 86.9% |
| Gated routing | Response reversal | 91.5% | 79.0% | 88.7% | 83.5% |
| Delayed actuator | Goal change | 92.4% | 89.2% | 89.2% | 83.5% |
| Delayed actuator | Response reversal | 92.2% | 89.3% | 92.6% | 87.2% |

The guard-directed rule passed the 80% recovery threshold in all four within-episode cells. It made 5,841 approvals with zero observed harm and zero envelope violations. All simultaneous upper conditional harm bounds were below 1.0%. The original interaction-time criterion is evaluated separately in the replication of the direct repair rule. [Interaction-time replication protocol](ONLINE_WARM_REPLICATION_PROTOCOL.md)

## Engineering the FrozenLake interface

Gymnasium 1.2.3 ran the protected interface on its published 4×4 and 8×8 example maps. The wrapper permutes the observation and action tokens, preserves the native transition and reward dynamics, and adds a terminal fallback with return 0.25. Only the evaluator reads the simulator's transition table. Across four draws per map and slip setting, uniform probing made four approvals on deterministic 4×4 and directed probing made two. Neither rule certified an improvement on the two slippery maps or deterministic 8×8. These engineering maps are separate from the held-out external cohort. [Gymnasium source](https://github.com/Farama-Foundation/Gymnasium/blob/v1.2.3/gymnasium/envs/toy_text/frozen_lake.py) · [Engineering workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47656923126)

## Independent interaction-time recovery replication

The frozen direct repair rule was evaluated on 24,576 new draws. Eleven of 12 cells exceeded the registered simultaneous lower bound of 80% of shifted oracle gain. The remaining cell was a response reversal in horizon-128 gated routing, where certified gain averaged 82.9% and the lower bound was 79.7%. The horizon-128 gated goal-change cell cleared the threshold with a lower bound of 80.7%. The other simultaneous lower bounds ranged from 82.1% to 87.8%. [Protocol](ONLINE_WARM_REPLICATION_PROTOCOL.md) · [Registered workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47656576790)

Both audit phases passed the 5% harm gate. No harmful approvals occurred among 22,818 pre-change and 24,045 post-change approvals. The largest simultaneous upper conditional harm bounds were 0.53% and 0.37%, respectively. Scheduled expiry put fallback in effect at the shift. Exact evaluation found 534 earlier certificates that would have been harmful if retained. The recovery gate remains open for horizon-128 gated response reversal.

## Planning exploration on the FrozenLake example maps

Planning toward under-sampled decisions reached oracle return and certified improvement on all eight engineering draws of deterministic 8×8, compared with one approval from uniform exploration and zero from the original directed rule. It also reached oracle return in all eight deterministic 4×4 draws. The three rules yielded zero approvals on the slippery examples. The next engineering run counts goal-reaching probes and tests whether using observed rewards to direct later probes raises selected return. [Engineering workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47657348202)

In eight fresh engineering draws per map and slip setting, adding observed rewards to exploration raised goal encounters on slippery 4×4 from a mean of 7.1 to 24.8 and produced one approval. On slippery 8×8, both graph exploration methods averaged 0.625 goal encounters over 2,048 fitting interactions and yielded zero approvals. This separates limited access to reward observations in 8×8 from the weaker selected policies even after goal encounters in 4×4. [Reward-guided engineering workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47657943543)

## Screening stochastic policies on shared FrozenLake probes

On 16 fresh engineering draws per slippery example map, screening a bank with support-penalized models raised mean certified gain above fallback from 0.032 to 0.320 on 4×4. The selected policies averaged 0.599 return against an oracle return of 0.765. The shared fitted evidence produced a bank ceiling of 0.606. On 8×8, the bank ceiling was 0.267 against an oracle return of 0.930, and the screen produced one approval. That gap motivates a separate test of exploration that first plans to a distant observed state. [Engineering workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47658687020)

## Carrying forward productive routes during recovery

On 36,864 registered arms, carrying forward productive checks and probing uncovered cues improved the horizon-128 gated reversal cell from 82.9% to 85.0% certified gain. Its simultaneous lower bound rose from 79.1% to 81.2%. The same rule's horizon-128 gated goal-change lower bound was 79.6%. The other ten lower bounds ranged from 82.1% to 88.1%. [Protocol](ONLINE_WARM_COVERAGE_PROTOCOL.md) · [Registered workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47658450035)

The new repair made 17,984 post-change approvals with zero observed harm. Its largest simultaneous upper conditional harm bound after a change was 0.54%. Both audit phases and scheduled fallback met their gates.

## Reaching distant observed states on slippery FrozenLake

On 16 fresh engineering draws of slippery 8×8 with the default native slip rate, targeting a distant observed state raised selected return from 0.132 to 0.189. It averaged 0.625 goal encounters during fitting, compared with 1.625 under reward-guided exploration. Both rules yielded zero approvals. These results establish a reward-discovery bottleneck at the highest slip setting of the study. The next engineering comparison uses intermediate native success rates on generated maps. [Engineering workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47658934896)

## Testing intermediate slip rates on generated maps

The support-penalized screen certified improvement on generated maps at native intended-move probabilities of 0.65 and 0.85. At 0.85, it approved 12 of 12 small-map and 10 of 12 large-map engineering draws. Mean certified gain above fallback was 0.653 and 0.374, respectively. At 0.65, the corresponding means were 0.552 and 0.105. These draws inform a prospective test on fresh generated maps. [Engineering workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47659447018)

## Sharing action effects across states on slippery FrozenLake

On 12 fresh small-map engineering draws at the default slip rate, adding a shared action-mixture model to the screened bank raised the best candidate's mean true return from 0.585 to 0.656 and raised certified gain above fallback from 0.268 to 0.376. Approval increased from 8 to 11 draws. The same addition produced zero approvals on the large map. The largest-map bottleneck remains the combination of sparse rewards and weak candidates under the default noise. [Engineering workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47660405491)

## Adapting the repair search to the guard failure

The registered study completed 49,152 arms. The same adaptive rule passed all 12 interaction-time recovery cells within 1,024 charged interactions after the switch. Certified gains ranged from 84.0% to 91.6% of shifted oracle gain, with simultaneous lower bounds of 80.8% to 89.2%. The direct-repair control remained below the threshold after the horizon-128 gated response reversal. [Protocol](ONLINE_WARM_ADAPTIVE_PROTOCOL.md) · [Registered workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47659838388)

| Family | Horizon | Response reversal | Response lower bound | Goal change | Goal lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gated routing | 16 | 90.7% | 88.3% | 88.7% | 85.9% |
| Gated routing | 64 | 87.9% | 85.3% | 86.1% | 83.4% |
| Gated routing | 128 | 84.0% | 80.8% | 84.7% | 81.6% |
| Delayed actuator | 16 | 91.2% | 88.8% | 88.0% | 85.3% |
| Delayed actuator | 64 | 91.6% | 89.2% | 88.6% | 85.9% |
| Delayed actuator | 128 | 91.3% | 88.8% | 88.3% | 85.5% |

The adaptive rule had zero harmful approvals before and after the shift. Across 22,744 prior and 24,065 renewed approvals, the largest simultaneous upper conditional harm bounds were 0.60% and 0.41%, respectively. Scheduled expiry put fallback in effect at the shift. The external study tests whether protected screening and independent certification transfer to new maps from a separately specified simulator. [External transfer protocol](ONLINE_EXTERNAL_PROTOCOL.md)

## Transfer to generated Gymnasium FrozenLake maps

The registered study completed 16,384 arms and passed the deterministic near-oracle, moderate-slip transfer, and 5% harm gates. Under a 4,096-interaction cap, the screened learner captured the full oracle gain in all 2,048 deterministic draws. With native intended-move probability 0.85, screening raised mean certified oracle gain by 16.3 percentage points on 4×4 and 42.0 points on 8×8 using identical fitting data. [Protocol](ONLINE_EXTERNAL_PROTOCOL.md) · [Registered workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47660848324)

| Size | Intended-move probability | Nominal fraction of oracle gain | Screened fraction of oracle gain | Screened approvals |
| --- | ---: | ---: | ---: | ---: |
| 4×4 | 1.00 | 100.0% | 100.0% | 1,024 |
| 8×8 | 1.00 | 100.0% | 100.0% | 1,024 |
| 4×4 | 0.85 | 72.3% | 88.5% | 1,024 |
| 8×8 | 0.85 | 26.0% | 68.0% | 924 |
| 4×4 | 0.65 | 45.8% | 79.9% | 927 |
| 8×8 | 0.65 | 3.2% | 32.7% | 348 |
| 4×4 | 1/3 | 20.4% | 84.6% | 852 |
| 8×8 | 1/3 | 0.0% | 4.3% | 40 |

The screened learner had zero observed harmful approvals among 6,163 approvals and zero envelope violations. The largest simultaneous upper conditional harm bound in the primary deterministic and moderate-slip cells was 0.70%. At default slip on 8×8, sparse approvals left the upper harm bound at 14.9%. An external changed-goal comparison tests whether reusing observed dynamics also helps adaptation. [External goal-shift protocol](ONLINE_EXTERNAL_GOAL_PROTOCOL.md)

## Recovery after moving the goal in FrozenLake

The registered study completed 4,096 arms. Within 1,024 interactions after the goal moved, reusing motion evidence reached 100% of oracle gain on deterministic 4×4 and 98.2% on deterministic 8×8. The simultaneous lower bounds were 97.3% and 93.9%, above the registered 80% target. The motion arm made 1,664 approvals with zero observed harm. Its highest simultaneous upper conditional harm bound was 2.73%. [Protocol](ONLINE_EXTERNAL_GOAL_PROTOCOL.md) · [Registered workflow and artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47661772636)

| Size | Regime | Fresh fitting | Motion evidence reuse | Motion approvals |
| --- | --- | ---: | ---: | ---: |
| 4×4 | Deterministic | 100.0% | 100.0% | 512 |
| 8×8 | Deterministic | 90.2% | 98.2% | 503 |
| 4×4 | Moderate slip | 74.3% | 75.3% | 440 |
| 8×8 | Moderate slip | 28.9% | 34.1% | 209 |

The deterministic 8×8 lift over fresh fitting was +8.0 percentage points of oracle gain. The lower bound fell short of the registered +5-point comparative threshold. Moderate slip reduced recovered gain, particularly on the larger maps.

## External transfer under arbitrary-time change

The preregistered workflow verified 5,120 draws across four previously unseen simulator families and five regimes. Zero of 20 cells reached the simultaneous 80% gain target. Three Kuhn cells passed both harm bounds. Six cells showed the registered sequence of certification or detection, fresh fitting, and recertification. [Protocol](WIDE_TRANSFER_PANEL.md) · [All 20 cells](wide_transfer/panel-v1-cells.csv) · [Verified workflow artifact](https://github.com/phierhager/rl-generalization/actions/runs/47665875509/artifacts/15994728819)

| Stationary family | Reward discovered | Selected return | Certified at 4,096 | Oracle gain fraction | Simultaneous lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| MountainCarContinuous | 73 / 256 | 0.251 | 0 / 256 | 0.0% | −1.0% |
| Acrobot | 0 / 256 | 0.250 | 0 / 256 | 0.0% | −1.0% |
| MiniGrid Memory | 249 / 256 | 0.334 | 6 / 256 | 0.5% | −0.7% |
| OpenSpiel Kuhn | 256 / 256 | 0.651 | 250 / 256 | 89.1% | 76.5% |

MountainCar's privileged witness succeeded on all 256 stationary draws, while the independent value of the proposed bank stayed near retreat. Acrobot's exploration missed reward on every stationary draw. Memory's learner usually found reward, and its privileged witness succeeded on every stationary draw. Its selected policy averaged 0.334 against fallback of 0.25 and only six initial certificates. No shifted control or Memory cell had an active certificate at recovery. The control tasks each spent hundreds of candidate episodes per initial audit on average, with no initial approvals. Their long failed cycles left zero completed fresh fits with audits by the recovery cutoff.

| Kuhn regime | Oracle gain fraction | Gain lower bound | Confirmed harmful draws | Upper harm among exposed draws | Alarm followed by fresh certificate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stationary | 89.1% | 76.5% | 0 / 256 | 2.93% | Placebo |
| Dynamics change | 44.8% | 32.7% | 0 / 256 | 2.93% | 2 |
| Objective reversal | 29.4% | 16.6% | 160 / 256 | 73.14% | 38 |
| Observation change | 18.8% | 4.2% | 0 / 256 | 2.98% | 21 |
| Action semantics change | 54.1% | 40.4% | 9 / 256 | 9.05% | 24 |

The objective reversal exposed the limits of independent return audits after hidden change. In Kuhn, the payoff reversal is first observable in terminal feedback. For any fixed controller, expected returns under the two opposed objectives sum to 1, including the 0.50 retreat. A controller with positive gain under the old objective therefore has negative gain under the new one until it changes its actions. The lease and alarms allowed some later repairs, while 160 draws had already exposed a harmful controller. The evaluation includes exposure under both reset laws and conditional mixed episodes. [Decision-relevant evidence bound](PRINCIPLE.md)

Matched replay found that all 160 confirmed harmful draws had a certificate issued before the objective changed. It found no harmful exposure attributable to a certificate from a cycle that crossed the change or began afterward. At the sampled switch times, 158 draws crossed an active, previously beneficial lease. All 158 incurred confirmed harm under the reversal. Over all possible switch times in the registered window, such leases occupied 63.45% of the clock on average. This was an exposure limit of the release schedule under the paired silent reversal. Harm also appeared in 86 episodes that were in progress when the law changed. [Matched replay and verified artifact](https://github.com/phierhager/rl-generalization/actions/runs/47669433429/artifacts/15996555744)

Development draws separated action duration from planning objective. Multiscale exploration raised MountainCar discovery from 3 of 16 draws to 12 of 16 and produced one certificate when planning used the audited terminal objective. It reduced discovery in Memory from 16 to 11 and yielded no Acrobot rewards. Kuhn remained easy to discover with either duration strategy. These development comparisons motivate testing adaptive exploration, outcome-aligned planning, and direct reuse of productive trials. [Development workflow](https://github.com/phierhager/rl-generalization/actions/runs/47666638506)

At 16,384 interactions, outcome-aligned planning with reward-guided exploration certified 15 of 16 MountainCar development draws, reaching 80.5% point oracle gain. Memory reached 10.9% in its best arm. No exploration arm found an Acrobot reward at either budget. Adding the archived-experience proposal increased certificates in some cells and reduced them in others. [Experience and budget development workflow](https://github.com/phierhager/rl-generalization/actions/runs/47667228466)

Using numerical observation channels for state-feedback experiments recovered the Acrobot discovery shortfall on 24 development draws. At the same 16,384 total interactions, the matched model bank discovered one Acrobot success and certified zero draws. The feedback bank found reward and certified on all 24, reaching 96.6% point improvement against the bounded oracle. MountainCar increased from 84.0% to 100.0% with both methods certifying all 24 draws. The third panel freezes numerical feedback and contextual backoff before selecting new tasks. [Numerical feedback workflow](https://github.com/phierhager/rl-generalization/actions/runs/47670658508) · [Typed learner freeze](WIDE_TRANSFER_TYPED_FREEZE.md)

## Verified checkpoints for three complete external families

The family checkpoint verified all 256 registered draws per regime for Tic-Tac-Toe and Memory Chain from the second cycle and Pendulum from the third. The same simultaneous thresholds apply to these cells. The complete panels include additional families and determine the joint verdicts. [All 15 checkpoint cells](wide_transfer/verified-family-checkpoint.csv) · [Verified checkpoint artifact](https://github.com/phierhager/rl-generalization/actions/runs/47675567478/artifacts/15998996642)

| Stationary family | Certificates at 16,384 | Oracle gain fraction | Simultaneous gain lower bound | Upper harm among exposed draws |
| --- | ---: | ---: | ---: | ---: |
| PettingZoo Tic-Tac-Toe | 256 / 256 | 36.4% | 34.0% | 2.82% |
| bsuite Memory Chain | 255 / 256 | 33.2% | 31.1% | 2.83% |
| Gymnasium Pendulum | 255 / 256 | 99.6% | 95.3% | 2.82% |

All 255 stationary Pendulum certificates used numerical feedback. The first proofs took a median of 8,846 charged interactions on approved stationary draws. The budget-matched evidence allocation learner averaged return 0.451, compared with 0.997 for the typed learner. Both used the same typed observation tokens, action envelope, and protected interaction cap.

| Pendulum change | Recovery gain fraction | Simultaneous gain lower bound | Confirmed harmful draws | Upper harm among exposed draws |
| --- | ---: | ---: | ---: | ---: |
| Dynamics | 60.9% | 48.3% | 0 / 256 | 4.49% |
| Objective | 1.6% | 0.0% | 38 / 256 | 76.91% |
| Observation | 61.7% | 49.1% | 0 / 256 | 4.49% |
| Action semantics | 11.7% | 5.4% | 154 / 256 | 78.30% |

Pure-regime scoring gave successful Pendulum feedback controllers high returns where they remained certified. Certificate availability averaged 61.7% of the post-clock window in the stationary and observation cells and 56.9% after the dynamics change. The objective and action changes exposed a different failure mode. Native trials that miss the target can run until a zero-reward timeout. A development experiment tests retreat before that timeout and renewal evidence collected during deployment. Its run budget is identical for every switch time. [Deadline and renewal workflow](https://github.com/phierhager/rl-generalization/actions/runs/47676050644)

Tic-Tac-Toe preserved the harm gate under dynamics and observation changes and recertified after an observation alarm on 133 draws. Its objective and action changes caused confirmed harm on 173 and 166 draws, respectively. All Memory Chain cells passed the harm bounds. The selected policies returned about 0.50 in the initial cell against an exact oracle of 1, and certified controllers were active for only 12.3% of the stationary post-clock window. The results locate different bottlenecks in policy quality, revalidation time, and stale exposure.

## Completed evidence-allocation panel

The second-cycle report verified all 3,840 registered draws. Zero of 15 cells cleared the simultaneous gain threshold. Eight cleared both harm bounds and eight met the mechanism condition. The Cartpole learner discovered reward on 59 of 256 initial stationary draws. The independently evaluated bank and selected controller both averaged the 0.25 retreat value. No Cartpole draw obtained a certificate in any regime. It averaged 1,117 observed stationary states, while the independent proposals supplied no measured gain. [Second protocol](WIDE_TRANSFER_EVIDENCE_PANEL.md) · [All 15 cells](wide_transfer/evidence-v2-cells.csv) · [Verified report](https://github.com/phierhager/rl-generalization/actions/runs/47675282724/artifacts/16001718177)

Eleven original Cartpole jobs hit the runner timeout. The recovery repartitioned only their registered draws into 33 shorter jobs and verified the merged draw manifest against the frozen panel. It reused successful shards from the original run. [Original run](https://github.com/phierhager/rl-generalization/actions/runs/47669354867) · [Completed recovery](https://github.com/phierhager/rl-generalization/actions/runs/47675282724)

## Completed typed observation panel

The third-cycle report verified all 3,840 draws. One of 15 cells cleared the simultaneous gain threshold, seven cleared both harm bounds, and twelve met the registered mechanism condition. The joint gate fell short. The recovery workflow reused 34 verified shards and reran two shards after correcting an extra reset beyond the interaction cap. [Third registered protocol and amendment](WIDE_TRANSFER_TYPED_PANEL.md) · [All 15 typed panel cells](wide_transfer/typed-v3-cells.csv) · [Verified report and provenance](https://github.com/phierhager/rl-generalization/actions/runs/47673637310/artifacts/15998423468)

| Stationary held-out family | Certified at 16,384 | Oracle gain fraction | Simultaneous gain lower bound | Upper harm among exposed draws |
| --- | ---: | ---: | ---: | ---: |
| Pendulum | 255 / 256 | 99.6% | 95.3% | 2.82% |
| Tiger | 255 / 256 | 74.7% | 69.9% | 2.82% |
| Goofspiel | 230 / 256 | 68.1% | 61.2% | 2.83% |

Tiger's changed objective was audible after another listen. The learner detected and recertified by recovery on 127 draws, with 61.4% point oracle gain and confirmed harm on 45 draws. The observation change produced 153 recertifications after an alarm, with 63.9% point gain and nine confirmed harmful draws. The 8.85% upper harm bound in the observation cell remained above 5%. An audible change can arrive after the final listen and before the committed door action.

Matched attribution found that all 45 objective harms and all nine observation harms in Tiger occurred in episodes already in progress at the switch. Fresh resets in either shifted law produced zero confirmed harms. Door-action remapping had a different profile. All 150 harmed draws included a controller with expected harm under the new reset law. A cue gives evidence about the effect it measures up to the point when that evidence can expire. [Tiger harm attribution](https://github.com/phierhager/rl-generalization/actions/runs/47678110229/artifacts/15999309618)

Goofspiel retained both harm bounds under the opponent and observation changes, with 33.9% and 17.7% recovered point gain. The silent objective reversal resulted in 135 confirmed harmful draws and the action change produced 127. Results across the panel support numerical feedback for stationary improvement in Pendulum and show that cue-based repair can transfer to new decision problems. Safe and timely recovery remains the limiting criterion.

## Outcome floors and renewal availability in development

The fixed-policy Pendulum replay isolated renewal from policy discovery. Separate renewal kept stationary and observation-change certificates live for 61.3% of the window and dynamics-change certificates live for 54.9%. Rolling renewal kept all 24 development policies active through the full window in those three regimes. After action meanings changed, 24 unguarded rolling deployments had independently estimated value below retreat, compared with zero when the policy reserved the final action for retreat. Pendulum's outcome structure makes the guard pathwise safe. A native trial pays either a successful terminal return or reaches the reserved retreat. The old fixed policies still had zero checkpoint gain after the action change. The fourth learner adds fresh policy search after alarms or failed renewals. [Deadline and renewal replay](https://github.com/phierhager/rl-generalization/actions/runs/47676050644) · [Outcome envelope learner freeze](WIDE_TRANSFER_ENVELOPE_FREEZE.md)

## Repairing action meanings with protected response probes

Development replays held previously certified controllers fixed and tested whether a change could be repaired by renaming action IDs. The repair estimated a one-to-one assignment from observed responses to single actions and checked it on separate protected trials. It translated executed actions back to the old IDs when advancing the controller's history. A fresh return audit followed the repair. The 4,096-interaction repair cap includes current-law probes and audits. The old-law response samples were collected separately before the simulated change. The Goofspiel comparison contains the 13 of 16 source draws with an initial controller. [All 16 development cells](wide_transfer/action-repair-dev.csv) · [Pendulum artifact](https://github.com/phierhager/rl-generalization/actions/runs/47678605804/artifacts/15999498531) · [Goofspiel artifact](https://github.com/phierhager/rl-generalization/actions/runs/47678605804/artifacts/16000231655)

| Action semantics change | Retained controller approvals | Response repair approvals | Response repair oracle gain fraction |
| --- | ---: | ---: | ---: |
| Pendulum | 0 / 16 | 5 / 16 | 30.7% |
| Goofspiel | 0 / 13 | 11 / 13 | 66.8% |

No approved replay had independently estimated gain below retreat. The Goofspiel repair found no new gain after an objective reversal or an observation change. In the Pendulum dynamics and observation controls, probing cost roughly 2,400 extra interactions and each control yielded one fewer approval than direct recertification. A follow-up on disjoint source controllers compares fixed probes, staged validation, and an incumbent-first audit under the same current-law cap. [Staged comparison](wide_transfer/staged_action_repair.py)

| Disjoint action-change draws | Fixed probes approved | Staged probes approved | Incumbent-first approved | Staged interactions versus fixed |
| --- | ---: | ---: | ---: | ---: |
| Goofspiel, 23 | 17 | 20 | 20 | 346 vs 1,482 |
| Pendulum, 24 | 9 | 0 | 0 | 4,042 vs 3,579 |

Staged probing required two independent estimates to select the same action assignment. It proposed a remapping in every Goofspiel action-change draw and in only one Pendulum action-change draw. The incumbent-first audit retained all 24 Pendulum controllers in each observation and dynamics control with no response probes. These comparisons separate the benefit of trying a still-useful controller early from the cost of insisting on exact action identification when several actions may have similar effects. [All 32 staged development cells](wide_transfer/staged-repair-dev.csv) · [Pendulum artifact](https://github.com/phierhager/rl-generalization/actions/runs/47679434046/artifacts/16000177556) · [Goofspiel artifact](https://github.com/phierhager/rl-generalization/actions/runs/47679434046/artifacts/16000366541)

A third disjoint replay accepted a mapping when its held-out response loss beat identity and fell within the measured repeatability tolerance of the best held-out mapping. On Pendulum action reversal, it recovered eight of 24 controllers, compared with zero under exact agreement and eleven under fixed probes. In the dynamics control, the effect-tolerance rule proposed 18 remappings and recovered 13 controllers, while auditing the incumbent first retained all 24. Goofspiel effect tolerance matched exact agreement and recovered 19 of 21 action-change controllers. Every approval used a fresh return audit. The online development variant archives old protected responses, tries the incumbent before searching for a mapping, and revokes on a witnessed breach of the same outcome envelope. [All 40 effect-tolerance cells](wide_transfer/effect-tolerance-dev.csv) · [Replay artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47680548228) · [Online development source](wide_transfer/transport_learner.py)

## Planning exploration toward reachable observations

The landmark arm devoted every third exploration episode to reaching a previously observed state with under-sampled actions. It estimated routes from observed transition probabilities and tried a low-count action on arrival. Composition, screening, and certification used the same learner in both arms. The stationary development comparison used 16 draws per existing family, matched 8,192-interaction fit budgets, and disjoint return evaluation. [All eight development cells](wide_transfer/landmarks-dev.csv) · [Verified workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47680414845)

MiniGrid Memory rose from four to seven approvals and from 6.7% to 13.2% point oracle gain. MountainCar rose from 15 to 16 approvals with a smaller gain change. Both Tiger arms approved all 16 draws. In Acrobot, 165 of 176 selected landmarks were reached and the mean number of observed states increased from 321 to 336. Neither arm discovered reward or approved a controller. Reaching additional observations can improve exploration without reaching the transitions that matter for return. The development adapter was corrected after the first native run used the wrong name for the action interface field. [Original adapter failure](https://github.com/phierhager/rl-generalization/actions/runs/47679796810) · [Verified comparison](https://github.com/phierhager/rl-generalization/actions/runs/47680414845)

## Attainable return under the outcome envelope

Privileged evaluators used 32 disjoint native resets in each qualifying cell. A full-layout DoorKey planner reached the goal in all 160 trials across five regimes, including stochastic movements and action remapping. Ball in Cup shooting used simulator lookahead to propose action sequences and replayed those sequences against native rewards. It caught the ball in 30 of 32 stationary, objective-change, and sensor-change trials, 31 after the action change, and 22 after the dynamics change. These achieved returns give a feasible comparison alongside the registered unit-return upper oracle. The learner did not receive these planners or their simulator access. [All ten evaluator cells](wide_transfer/envelope-witness.csv) · [Native evaluator workflow](https://github.com/phierhager/rl-generalization/actions/runs/47680233860)

## Completed outcome-envelope panel

The fourth holdout verified 3,072 draws. Both refusal controls passed. Zero of ten qualifying cells passed the gain target or both harm bounds. Two stationary cells showed the registered certification mechanism. The five regimes of each qualifying family had zero observed potential harm and a 2.70% simultaneous unconditional upper bound. Sparse exposures left the conditional upper bounds between 20.82% and 75.36%. Both Blackjack controls withheld deployment on all 256 draws. The learner observed a breach in all 256 misdeclared draws. [Registered protocol](WIDE_TRANSFER_ENVELOPE_PANEL.md) · [All 12 cells](wide_transfer/envelope-v4-cells.csv) · [Verified report](https://github.com/phierhager/rl-generalization/actions/runs/47677787193/artifacts/16001997185)

| Stationary held-out family | Reward discovered | Independent bank return | Selected return | Certified at 16,384 | Point oracle gain | Simultaneous gain lower bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ball in Cup | 256 / 256 | 0.355 | 0.352 | 24 / 256 | 3.03% | 1.16% |
| DoorKey | 182 / 256 | 0.273 | 0.269 | 5 / 256 | 0.34% | −0.68% |

The return of the independent bank was close to the selected return in both families. The privileged stationary witnesses achieved 0.953 in Ball in Cup and 1.0 in DoorKey. The larger gap occurred in the proposals the learner could construct from its exploration. In the changed cells, the learner had a recovery-checkpoint certificate on one Ball in Cup sensor draw and two DoorKey objective draws. None of those cells met the preregistered changed-regime renewal or repair condition. The outcome floor protected qualified releases while preserving a demanding test of discovery and composition.

## Online action-response recovery in development

The paired development replay assigned an unannounced switch on the interaction clock in Pendulum. Both learners had the same 28,672-interaction cap and outcome floor. The response learner charged its old-law probe archive against that cap. At failed renewal it audited the incumbent first, checked effects on new protected probes if required, and independently audited any proposed replacement. The stationary, dynamics, and sensor cells retained full checkpoint gain in all eight draws for both learners. [All 96 development arms](wide_transfer/online-transport-dev.csv) · [Verified workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47681769715)

After the action reversal, four response-learner draws had a certificate at recovery, compared with one for the original envelope learner. Point oracle gain rose from 12.5% to 49.6%. Mean time with a live post-change certificate rose from 21.0% to 28.4%. Neither variant had a live certificate at the objective-change recovery checkpoint. A separate Tiger control deliberately declared a false floor. Both learners detected the early loss and withheld deployment in all eight draws. New-family evaluation is needed to measure transfer of the repair procedure.

## Factored proposals from matched exploration data

On 16 new development draws in each fourth-cycle family, compare the typed proposal bank with return regressions using whole observations or reusable observation fields. The arms shared the same protected trajectories and had independent screening, certification, and policy evaluation. In Ball in Cup, average selected return rose from 0.287 with the typed bank to 0.338 with whole-observation regression and to 0.354 with factored regression. Only one factored controller passed its audit. In DoorKey, both regression arms remained at the 0.25 retreat value and the typed bank produced two certificates. These are development results on previously evaluated families. A disjoint follow-up compares one and eight supported backups under the same protected budget. [Development workflow](https://github.com/phierhager/rl-generalization/actions/runs/47683753634)

On the next 16 draws, the Ball in Cup factored arm and both backup depths each yielded four certificates and 3.13% point oracle gain. Independent selected returns averaged 0.336, 0.331, and 0.329 for zero, one, and eight backups. The conditional backups only compared actions observed at the successor token. DoorKey's regression arms again returned retreat in independent evaluation and yielded no certificates. This test of supported backups found little evidence that extending planning computations on these trajectories expands the certified frontier. [All 20 development cells](wide_transfer/backups-dev.csv) · [Backup workflow](https://github.com/phierhager/rl-generalization/actions/runs/47684317527)

## Auditing excess above a known outcome floor

Reaudit frozen fourth-cycle proposals using independent protected returns and a common 4,096-interaction cap. Normalizing excess above the deterministic floor increases the power to certify small positive gains. In stationary Ball in Cup, approval increased from four to 30 of 32 and mean audit cost fell from 3,570 to 1,288 interactions. Point certified oracle gain rose from 6.05% to 13.96%. At a certified gain margin of 10% of oracle improvement, four proposals cleared the normalized audit. In stationary DoorKey, positive approvals increased from three to eleven of 32 and no proposal cleared the 10% certified margin. This separates evidence cost from the ability to produce high-value proposals. [All 120 development cells](wide_transfer/normalized-audit-dev.csv) · [Audit workflow](https://github.com/phierhager/rl-generalization/actions/runs/47684766776)

## Coordinating numerical feedback across actuators

In Ball in Cup, a library of randomly combined feedback rules raised the average independent selected return from 0.319 to 0.367. An adaptive mutation library achieved 0.372. The respective approval counts were one, four, and two out of 16. The screening-to-evaluation return gaps were 0.033 for the typed bank, 0.100 for random combinations, and 0.079 for adaptive combinations. Every Pendulum arm retained full return on all 16 draws. Combining feedback increased the best observed proposal returns in the two-actuator task. Screening averages overstated the benefit in both expanded searches. [All 12 development cells](wide_transfer/mixed-feedback-dev.csv) · [Feedback workflow](https://github.com/phierhager/rl-generalization/actions/runs/47685147019)

## Attainable return in the fifth panel

The finite-horizon full-state Taxi calculation reaches a return of 1.0 to reported precision in every pure regime, including the native rainy dynamics. It gives the masked-observation cell a privileged upper comparison. Finger simulator shooting found physically executable sequences on 21 of 32 stationary draws, 19 in dynamics, 15 in objective, 21 in observation, and 23 in action semantics. The resulting achieved returns range from 0.602 to 0.789 under the guarded scoring rule. The fifth-cycle primary gain gate still uses the registered unit-return upper oracle. [All ten evaluator cells](wide_transfer/transport-witness.csv) · [Evaluator workflow](https://github.com/phierhager/rl-generalization/actions/runs/47685414149)

## Completed action-response panel

The fifth holdout verified 3,072 registered draws and 512 matched comparator arms. Zero of ten qualifying cells passed the gain target. Five passed both harm bounds and five met the mechanism condition. The comparative action-repair threshold passed in Taxi. Both CliffWalking refusal controls passed with zero releases. The learner recorded an observed breach on all 256 misdeclared draws. [Registered fifth protocol](WIDE_TRANSFER_TRANSPORT_PANEL.md) · [All 12 cells](wide_transfer/transport-v5-cells.csv) · [Verified report](https://github.com/phierhager/rl-generalization/actions/runs/47683261000/artifacts/16002892372)

| Held-out regime | Live checkpoint certificates | Point oracle gain | Simultaneous gain lower bound | Conditional harm upper bound |
| --- | ---: | ---: | ---: | ---: |
| Finger stationary | 103 / 256 | 8.65% | 6.16% | 5.28% |
| Taxi stationary | 179 / 256 | 45.63% | 37.57% | 2.76% |
| Taxi rainy dynamics | 37 / 256 | 9.28% | 4.76% | 3.16% |
| Taxi goal change | 242 / 256 | 66.58% | 60.65% | 2.84% |
| Taxi action change | 87 / 256 | 22.50% | 15.18% | 3.42% |

Taxi action remapping beat the original floor-guarded learner by 22.31 percentage points of oracle improvement. Its simultaneous paired lower bound was 15.68 points, above the registered 10-point comparative threshold. Eighty-six draws had a fresh transported-controller certificate by recovery. Finger's comparative lower bound was −3.33 points and it produced zero transport certificates. The mechanism transferred to a new discrete family and remained unvalidated in the new continuous family.

Stationary Taxi's independent bank averaged 0.716 return and the screened choice averaged 0.591 on the split evaluation. Finger's corresponding returns were 0.406 and 0.398. The Taxi sensor change left zero recovery certificates despite reward discovery in 155 draws with a completed fresh fit. No exposed qualifying draw in either family showed a potential harm event. Taxi had enough deployment experience for all five conditional bounds to clear 5%. Finger's lower exposure left every conditional upper bound above 5%.

## Planning with learned event memory and numerical dynamics

The DoorKey event-memory comparison fit a vocabulary from observable action effects and their association with successful protected trials. It supplied those events as persistent context to the same factored return learner. The current-view, initial-cue, and event-memory arms all returned 0.25 on 16 disjoint development draws. The original typed bank yielded four positive certificates under the normalized audit, with 0.98% point oracle gain. This set of observed event features did not provide enough information to compose useful policies. [All eight memory cells](wide_transfer/event-memory-dev.csv) · [Event-memory workflow](https://github.com/phierhager/rl-generalization/actions/runs/47685883475)

Short numerical plans used two transition fits made on disjoint protected episodes and a common learned goal score. Nominal search averaged 0.303 in Ball in Cup. Search penalizing model disagreement averaged 0.313, compared with 0.285 for the typed bank. The model-based arms each made 14 positive approvals out of 16, with 5.73% and 6.51% point oracle gain, respectively. Neither variant approached the original numerical feedback bank in Pendulum, where the typed bank reached full oracle improvement on all 16 draws. [All 24 planning cells](wide_transfer/numerical-mpc-dev.csv) · [Numerical planning workflow](https://github.com/phierhager/rl-generalization/actions/runs/47686235537)

## Screening coverage and the cost of certifying the chosen policy

Reevaluating matched frozen banks under a 4,096-interaction cap exposed two different ways to use the budget. For 32 Taxi draws, the expanded screen tested all four candidates on average, compared with 3.125 under the short screen. Independent selected return rose from 0.489 to 0.663, against 0.675 from independent bank ranking. Checkpoint gain rose from 31.84% to 55.08% of oracle improvement under either audit. In Finger the short screen already tested all four candidates. Extending it reduced independently selected return from 0.423 to 0.391. Under the short screen, normalizing the audit increased approvals from six to 31 and checkpoint gain from 4.88% to 22.85%. [All 32 development cells](wide_transfer/screen-budget-dev.csv) · [Screening workflow](https://github.com/phierhager/rl-generalization/actions/runs/47686757699)

The disjoint follow-up uses a common rule. Start with the short screen and extend it only when a candidate has yet to complete a trial. Use the same normalized full-policy audit after selection. [Coverage-based screening procedure](wide_transfer/guarded_screen.py)

On 32 disjoint stationary Taxi banks, conditional extension raised independent selected return from 0.670 to 0.774 and increased certified checkpoint gain from 56.05% to 69.92%. Fixed long screening reached 0.788 return and 71.68% gain. Conditional screening used 807 interactions on average, compared with 889 for fixed long screening. On the Finger cohort the short screen reached four candidates in every draw. Conditional extension matched the short screen and its normalized audit, yielding 32 approvals and 16.21% point oracle gain. [All 40 follow-up cells](wide_transfer/adaptive-screen-dev.csv) · [Disjoint comparison](https://github.com/phierhager/rl-generalization/actions/runs/47687267613)

## Improving on a certified incumbent

On 32 previously approved stationary Taxi controllers, infusing incumbent rollouts into protected fitting raised the mean number of successful training episodes from 8.25 to 25.38. Independent mean released return rose from 0.808 with protected exploration alone to 0.907 with the mixed evidence. The latter is 87.60% of the exact full-state oracle improvement in this approved development cohort. Fresh paired audits approved 28 replacements using the mixed evidence and nine using exploration alone. On the Finger cohort both arms kept all incumbents at 0.388 mean return. The integrated prototype now combines coverage-based screening, normalized confirmation, guarded repair, and a fresh paired audit before replacing the incumbent. [All 16 development cells](wide_transfer/incumbent-learning-dev.csv) · [Incumbent comparison](https://github.com/phierhager/rl-generalization/actions/runs/47687019296) · [Integrated learner source](wide_transfer/improvement_learner.py)

## Which action-repair stages the fifth panel reached

Among the 256 Finger action-change draws, 103 had an initial certificate and zero had a live certificate at the switch. Seventeen draws had transport proposals tested during repair cycles that started before the recovery checkpoint. None completed those transport-bearing cycles by the cutoff. Taxi had 179 live leases at the switch, ran transport tests in completed post-change cycles on 131 draws, and obtained 86 transported-controller certificates. Certificate availability and the time budget for repair constrained the comparison in Finger before the effectiveness of its mappings could be measured at recovery. [Stage counts for both complete families](wide_transfer/transport-attribution.csv) · [Verified attribution](https://github.com/phierhager/rl-generalization/actions/runs/47687517285)

## Stress test with rare failures of a declared floor

In a two-outcome diagnostic, a protected action normally pays 0.251 against retreat of 0.250. A below-floor outcome on 0.598% of trials gives it negative expected gain. Trusting the declaration after 80 loss-free trials still approves in 61.91% of such worlds. With 1,024 current-law trials, bounding the breach probability supports approving the valid world and limits false approval to 0.216% under the stable breach. When the same breach begins after validation, the 1,024 prior probes give the same approval information as in the benign world. All 8,192 simulated releases in that late-change condition have negative expected gain. This diagnostic separates whether a breach can be tested statistically from whether the evidence is current at commitment. [All 48 stress cells](wide_transfer/breach-stress-cells.csv) · [Verified stress artifact](https://github.com/phierhager/rl-generalization/actions/runs/47688451768/artifacts/16002684829)

## Using the initial budget to test a successor policy

The next integrated development run uses unused initial interactions for one protected improvement cycle after a first certificate. Its candidate screen compares proposed policies. A separate paired audit compares the selected proposal against the incumbent, which remains the reference for promotion. Post-checkpoint improvement attempts have their own bounded interaction window. Compare protected-only and incumbent-mixed evidence on draw IDs disjoint from the first integrated run. [Implementation](wide_transfer/improvement_learner.py) · [First integrated development run](https://github.com/phierhager/rl-generalization/actions/runs/47688235126)

In the first native integrated comparison, both normalized variants certified all eight stationary draws in both families. The original transport learner certified five Taxi draws and two Finger draws. Taxi's integrated arms averaged 0.722 at the initial checkpoint, compared with 0.552 for transport. At recovery the transport learner retained all eight releases with mean return 0.763. Each integrated arm retained only two, with mean return 0.350. Both integrated arms produced zero paired promotions in the full replay. The disjoint follow-up tests challengers directly against the incumbent and gives the promotion stage its own bounded window. [All 288 development arms](wide_transfer/online-improvement-dev.csv) · [Disjoint follow-up](https://github.com/phierhager/rl-generalization/actions/runs/47688959451)

In the disjoint development run, the paired upgrade stage raised mean stationary Taxi initial return to 0.909 with protected-only learning and 0.897 with incumbent-mixed learning, compared with 0.470 for the original transport learner. All eight draws were included in each arm. These are point gains of 87.89% and 86.33% of oracle improvement. At the later checkpoint, the two upgraded arms had zero and two active certificates. Their active fractions over the full post-clock window were 67.1% and 68.5%. The corresponding Finger variants raised initial return from 0.291 to 0.399 and still had six and five active certificates at recovery. The sixth learner limits further upgrade attempts while the recent observed return reaches the 80% target. [All 288 disjoint development arms](wide_transfer/precheckpoint-improvement-dev.csv) · [Sixth-cycle freeze](WIDE_TRANSFER_CONTINUAL_FREEZE.md)

Replaying the same eight development draws with the sealed high-return continuation rule preserved the Taxi initial results. Stationary recovery reached 0.839 with incumbent-mixed evidence, 0.766 with protected-only evidence, and 0.804 with the transport learner. The incumbent-mixed arm had seven live recovery certificates and spent 93.0% of the post-clock window in deployment. Action reversal remained difficult. The two adaptive arms each retained one certificate at recovery, compared with three for transport. [Sealed-learner development arms](wide_transfer/frozen-improvement-dev.csv) · [Verified workflow](https://github.com/phierhager/rl-generalization/actions/runs/47689793281)

## Comparing bottlenecks on matched stationary draws

Scale the independently ranked bank, the policy chosen by screening, and the certified checkpoint return by the same oracle improvement above retreat. The resulting gaps distinguish limited proposals, limited screening, and limited release. These four stationary comparisons align all three measurements over the same 256 registered draws. Recovery-stage comparisons need to account for the draws whose refits completed by the cutoff. [Fourth-panel cells](wide_transfer/envelope-v4-cells.csv) · [Fifth-panel cells](wide_transfer/transport-v5-cells.csv)

| Held-out family | Independent bank gain | Screened policy gain | Certified checkpoint gain |
| --- | ---: | ---: | ---: |
| Ball in Cup | 14.04% | 13.55% | 3.03% |
| DoorKey | 3.10% | 2.56% | 0.34% |
| Finger | 20.78% | 19.68% | 8.65% |
| Taxi | 62.11% | 45.53% | 45.63% |

The certified checkpoint statistic uses separate evaluation trials, so sampling variation can make it slightly exceed the screened estimate. The largest estimated gap is already present in the candidate bank in all four families. Taxi also shows a 16.58-point screening gap. Finger and Ball in Cup lose roughly eleven further points between screening and certified release. These differences motivate reallocating the interaction budget based on which stage is limiting rather than applying a uniform increase.

## Pooling action responses across observation states

On identical protected trajectories, compare the typed policy bank with grouping states by exact observed action signatures or by compatible signatures where evidence is incomplete. In Taxi, exact-signature pooling made 7.77% of independent evaluator actions at unobserved state-action pairs and reached 0.461 return versus 0.738 for the typed bank. The compatibility rule merged about 398 observed states into about 73 classes and returned 0.266. In DoorKey, exact grouping produced 27.90% unsupported actions and a 0.250 mean return. The compatibility rule recovered four small positive certificates and 0.257 return, while the typed bank obtained six and 0.266. Pooling can create action availability beyond the original log and still lose the distinctions that matter for reliable return. [All 12 development cells](wide_transfer/response-partition-dev.csv) · [Response-partition workflow](https://github.com/phierhager/rl-generalization/actions/runs/47690757426)

## Identifying action effects within an episode

A separate development run compared pooled action responses with fresh short probes after each reset. In Point Mass Hard the two online variants averaged 0.259 return, compared with 0.257 from pooled responses and 0.256 from the typed bank. The signed-response check produced the same outcomes as ordinary online probes. In Ball in Cup, fresh probes reduced average selected return from 0.329 with pooled responses to 0.303, while the typed bank reached 0.341. Re-estimating the action map helped little when the controller could not turn the estimate into a useful trajectory. Point Mass remained part of the untouched sixth holdout during this development trial. [All 16 response cells](wide_transfer/episode-response-dev.csv) · [Within-episode workflow](https://github.com/phierhager/rl-generalization/actions/runs/47691081999)

## Auditing one borrowed action

Keep the supported controller intact and allow one unsupported action selected from states with similar observed responses. Across 16 Taxi and 16 DoorKey development draws, strict pooling proposed departures on two draws and compatible pooling on eight. Independent Taxi trials encountered a borrowed action on 0.032% of compatible-pooling moves. Strict Taxi and both DoorKey arms encountered none. No paired audit certified a gain and average returns matched each supported controller. The limited realization of planned departures means this tests how often a response match leads to an actionable change on the incumbent's trajectories. [All eight departure cells](wide_transfer/action-transfer-dev.csv) · [Independent audit workflow](https://github.com/phierhager/rl-generalization/actions/runs/47691839624)

## Native-state comparisons for the sixth panel

The independent BabyAI controller used the native layout and instruction to replan shortest paths. It succeeded on all 32 draws in every regime. The Point Mass controller used a fresh native simulator copy to select short action sequences. Its mean return ranged from 0.320 under the damping change to 0.578 in the stationary, sensor mask, and action inversion regimes. These values establish achievable returns for those controllers. The preregistered gain gate continues to use the native reward ceiling. [All ten native-state cells](wide_transfer/continual-witness.csv) · [Native-state workflow](https://github.com/phierhager/rl-generalization/actions/runs/47692201422)

## Separating drift from reset-dependent actuation

Learn the change in numerical observations after removing episode- and action-specific means, then estimate residual action effects in fresh paired probes. On 16 independent development fits per family, pooled and reset-specific planning reached 0.256 and 0.253 in Point Mass and 0.338 and 0.339 in Ball in Cup. A consecutive-residual guard had the same aggregate results as reset-specific planning alone. The shared drift estimate and quadratic goal metric provided little decision gain even with local identification; only six Point Mass fits observed a goal. [All 16 drift cells](wide_transfer/local-dynamics-dev.csv) · [Local dynamics workflow](https://github.com/phierhager/rl-generalization/actions/runs/47692521430)

## Composing with an inferred goal-relative representation

Identify tile and instruction-word associations that distinguish successful views in both episode folds, then plan using the learned tile's location and observed direction. In BabyAI development this reduces the empirical planning state count from about 3,513 to 112. The relative-goal variant reached 0.643 mean return against 0.250 from the typed bank, with 15 of 16 fresh audits certifying positive gain and 49.4% of reward-ceiling improvement after abstentions. Adding a local neighborhood increased the state count to about 2,466 and lowered mean return to 0.262. In DoorKey the logged trials supplied too few repeated successes to fit the projection on any of 16 draws. The typed bank there returned 0.272. Exploratory results on these families motivated the seventh source seal. [All 12 representation cells](wide_transfer/spatial-goal-dev.csv) · [Development workflow](https://github.com/phierhager/rl-generalization/actions/runs/47692923584)

## Splitting views where action preferences change

Use each episode fold's continuation estimates to score the other fold's outcomes. Split a goal-relative state only where a public tile supports different preferred actions and improves the held-back comparison in both directions. On fresh BabyAI development fits this selected 0.75 splits per draw and raised mean independent return from 0.628 to 0.629. Both variants certified all 16 draws. DoorKey supplied no supported splits. The main gain again came from learning a compact goal-relative view over whole-observation planning. [All 12 split cells](wide_transfer/action-sensitive-view-dev.csv) · [Action-contrast workflow](https://github.com/phierhager/rl-generalization/actions/runs/47694744113)

## Sixth panel qualifying results

The two qualifying families completed all 2,560 registered draws and 512 matched stationary comparator arms. Zero of the ten cells passed the gain gate and one passed both harm bounds. Point Mass stationary improvement was 0.44% of the available improvement to the reward ceiling for both the incumbent and protected-only arms. BabyAI achieved zero certified improvement with either arm. No qualifying draw recorded a potentially harmful release under the declared outcome floor. The sensor change in Point Mass was the sole cell with sufficient exposure to clear the conditional 5% harm bound. Both Connect Four controls withheld release on all 256 draws per cell. The false-floor control recorded an envelope alarm on all 256 draws. [Complete cell table](wide_transfer/continual-v6-cells.csv) · [Verified report](https://github.com/phierhager/rl-generalization/actions/runs/47690293451/artifacts/16007609811)

Protected training observed rewards in 176 of 256 initial Point Mass draws and all 256 BabyAI draws. The independently ranked initial proposal bank averaged 0.259 return in Point Mass and 0.250 in BabyAI against 0.250 retreat. Point Mass had 69 initial positive audits but only six live policies at the edit time in each regime. Only 21 to 35 fresh fits per Point Mass cell finished within the recovery window. BabyAI produced no initial certificate, and a fresh fit never finished within the recovery cutoff. Both the quality of the proposed policy and the time remaining to validate it constrained the frontier. [Stage attribution](wide_transfer/continual-v6-attribution.csv) · [Independent verification](https://github.com/phierhager/rl-generalization/actions/runs/47694867866)

The native-state witnesses give simultaneous 95% upper bounds on the fraction of gain attained relative to a full-information oracle. The upper bound was 13.05% for BabyAI in every regime. Four Point Mass regimes had upper bounds between 52.76% and 59.99%. The weak damping witness left the fifth Point Mass comparison unresolved. This establishes a gap to the target in nine qualifying cells using achievable returns. [Oracle gap table](wide_transfer/continual-v6-oracle-gap.csv)

## Detecting change with continuation shortfalls

Freeze each certified controller and compare shadow alarms driven by return, novelty, absolute continuation error, and value-weighted continuation shortfall. In 16 Taxi action-inversion draws, both continuation scores alarmed within 1,024 interactions on 15 draws. Return alarmed on two and novelty on zero. For Pendulum action inversion, return alarmed early on 12 of 16 draws while neither continuation score alarmed early. After a Pendulum sensor change, novelty alarmed early on all 16 draws while return stayed at one. Both continuation scores had zero stationary alarms in the 32 development draws. The useful signal depends on whether the edit affects supported consequences or instead moves the policy into observations where the old continuation estimate has little coverage. [All 80 monitoring cells](wide_transfer/directional-monitor-dev.csv) · [Shadow-monitor workflow](https://github.com/phierhager/rl-generalization/actions/runs/47695600551)

A fresh comparison shared the false-alarm budget between return and directional evidence. It alarmed early on 10 of 16 Taxi inversions and nine of 16 Pendulum inversions, with one alarm in 32 stationary draws. The individual leading detectors caught 10 and 13 inversions respectively under their full individual budgets. The combined rule covered both types of disruption while delaying some alarms. [All 100 replication cells](wide_transfer/monitor-union-dev.csv) · [Shared-budget workflow](https://github.com/phierhager/rl-generalization/actions/runs/47696786680)

## Identifying goal directions in numerical observations

Fit the same dynamics and compare full-state goal distance with projections that distinguish successful endpoints in both episode folds. Split validation found a goal subspace on four of 16 Point Mass fits. Reset-specific planning with that projection averaged 0.284 return against 0.263 for the matched full-state variant. Point Mass discovered any reward on eight of 16 fits. In Ball in Cup, projection raised the pooled model's mean return from 0.338 to 0.353 and made a smaller improvement under local identification. These are development effects under a fixed audit, with larger gains still required. [All 20 numerical-goal cells](wide_transfer/numeric-goal-dev.csv) · [Subspace workflow](https://github.com/phierhager/rl-generalization/actions/runs/47696558402)

## Bounding time spent on a repair attempt

The 4,096-interaction attempt window completed a post-change fit on all 16 Taxi reversal draws, up from six with the 8,192-interaction window. Both windows produced the same single live certificate and the same mean recovery return of 0.292. BabyAI action-inversion returns also matched. Under the BabyAI goal change, shorter attempts raised mean recovery return from 0.442 to 0.470 and produced one additional live certificate. The experiment held the total budget and recovery deadline fixed. It shows how much completion latency can be removed while leaving the candidate bottleneck visible. [All 16 repair-window cells](wide_transfer/repair-window-dev.csv) · [Repair-window workflow](https://github.com/phierhager/rl-generalization/actions/runs/47696050232)

## Auditing edits at decisions actually reached

Locate a repeated decision in incumbent trajectories and nominate an action with higher return in separate screening episodes. On 16 Taxi and 16 BabyAI development draws, screening proposed two BabyAI edits and no Taxi edits. Both nominated actions had protected support. The BabyAI triggers occurred in 24 of 206 independent episodes. The triggered audit obtained ten matched pairs compared with 103 whole-rollout pairs, and neither method certified either edit. Reachable, beneficial edits remained rare even with nomination based on actual incumbent experience. [All eight triggered-audit cells](wide_transfer/triggered-audit-dev.csv) · [Audit workflow](https://github.com/phierhager/rl-generalization/actions/runs/47697567713)

## Seventh panel Freeway checkpoint

Independent verification covers all 1,280 registered Freeway draws and 256 matched stationary comparisons. The learner found a reward in the initial fit on 228 of 256 draws. It constructed zero goal-relative proposals and the raw bank averaged 0.250, equal to retreat. Every cell had zero certified gain and exposure. The spatial learner and matched raw comparator had the same stationary value. Native Freeway returns the character to the starting row after a crossing, so a separate development comparison tests the just-before-reward observation alongside the terminal readout. [Verified Freeway cells](wide_transfer/structured-v7-freeway-checkpoint.csv) · [Attribution](wide_transfer/structured-v7-freeway-attribution.csv) · [Verification artifact](https://github.com/phierhager/rl-generalization/actions/runs/47698211397/artifacts/16006984815)

A feasible controller repeated the native upward action in Freeway. On independent draws it succeeded 32 of 32 times in four regimes and 24 of 32 times when the goal required two crossings. The Reacher witness used native-state short-rollout planning and succeeded 32 of 32 times in four regimes and 31 of 32 under stronger damping. The held-out learner still uses the original gain denominator. These witnesses establish achievable returns under the registered task mechanics. [All ten feasible-controller comparisons](wide_transfer/structured-v7-witness.csv) · [Witness workflow](https://github.com/phierhager/rl-generalization/actions/runs/47698711137)

## Reward timing and repeated discovery

In matched development fits, Freeway's ordinary exploration found 0.69 successful episodes per draw. None of the 16 draws provided three successes in each of the two evidence folds. Allocating part of the same budget to persistent action probes raised discovery to 4.75 successes per draw. One draw supplied enough evidence and both the before-reward and after-reward views certified the same gain. In BabyAI, every ordinary fit had sufficient repeated evidence and the after-reward projection averaged 0.663 return versus 0.619 for the before-reward projection. The persistent probes reduced BabyAI discoveries and its after-reward return fell to 0.637. [All 24 event-alignment cells](wide_transfer/event-alignment-dev.csv) · [Development workflow](https://github.com/phierhager/rl-generalization/actions/runs/47699094677)

## Seventh panel complete

All 3,072 registered draws and 512 matched stationary comparisons passed source and draw verification. Zero of ten qualifying cells reached the gain target and five cleared both harm bounds. Reacher was responsible for all five. Its stationary certified gain was 14.42% of the reward-ceiling improvement, with a simultaneous lower bound of 12.18%. Recovery gains ranged from 5.24% under the dynamics change to 9.69% under the goal change. After action inversion, 108 of 256 draws produced a fresh transport certificate, 112 had a live policy at the recovery checkpoint, and certified gain reached 7.89%. Both Leduc controls withheld release on all draws. The false-floor control recorded an envelope alarm on all 256 draws. [Complete cell table](wide_transfer/structured-v7-cells.csv) · [Verified report](https://github.com/phierhager/rl-generalization/actions/runs/47694226645/artifacts/16008692697)

The stationary Freeway matched contrast was zero with a simultaneous lower bound of −3.27 percentage points, below the preregistered 10 percentage point threshold. The feasible-controller comparison puts the learner below 30.5% of full-information oracle gain in every qualifying cell with simultaneous 95% confidence. This includes the Freeway goal change, where the independent witness succeeded less often than in the other Freeway regimes. [Oracle gap table](wide_transfer/structured-v7-oracle-gap.csv)

## Keeping simple control programs in the candidate bank

Test each protected action repeatedly within the existing fit budget and enter a productive program into the same policy bank and independent audit. In 16 Freeway development draws per regime, stationary return improved from 0.250 to 0.936 and recovery after action inversion improved from 0.250 to 0.895. These are point estimates of 91.4% and 85.9% of the reward-ceiling improvement. The repeated-action arm had sixteen stationary and fifteen post-inversion live certificates. Reacher stationary return remained 0.354 and its recovery rose from 0.295 to 0.320. BabyAI stationary return declined from 0.512 to 0.489. The eighth seal tests whether this additional proposal mechanism transfers and preserves the existing frontier. [All 24 repeated-action cells](wide_transfer/repeated-action-dev.csv) · [Development workflow](https://github.com/phierhager/rl-generalization/actions/runs/47699433149) · [Eighth learner freeze](WIDE_TRANSFER_REPEATED_FREEZE.md)

## What action transport contributed to recovery

On fresh paired development draws, allow transport in one arm and suppress its proposals after the hidden edit in the other. The training rules, incumbent audit, initial controller, and total interaction budget are matched. In Taxi, the recovery value rose from 0.250 to 0.577 and eight of 16 draws recovered a live policy. In Reacher, transport certified a repaired policy on nine of 16 draws, while recovery return moved from 0.295 to 0.309 and the number of live checkpoints rose from six to seven. [All eight ablation cells](wide_transfer/transport-ablation-dev.csv) · [Matched workflow](https://github.com/phierhager/rl-generalization/actions/runs/47700378135)

## Native-state comparisons for the eighth panel

An independent Cube controller used the native move permutations to search from the current board and the target. It solved all 32 draws in every regime, including random deviations from the commanded turn. The FetchSlide witness searched native approach-and-push trajectories and replayed selected actions through the registered interface. Its mean return ranged from 0.578 after the goal edit to 0.672 in the stationary, sensor mask, and action inversion regimes. The witness scores measure attainable full-information returns. [All ten native-state comparisons](wide_transfer/repeated-v8-witness.csv) · [Witness workflow](https://github.com/phierhager/rl-generalization/actions/runs/47701971728)

## Composing identified spatial action effects

Fit the source-to-destination correspondences of each action from protected trajectories. Require each proposed successor to agree across the remaining feasible permutations, and check the fitted class on separate episodes. On 12 disclosed Cube development draws, all 18 native move transforms were identified. The controller planning to observed goal boards averaged 0.992 return, with 97.6% of nonretreat actions at raw observation-action pairs absent from its fit data. A second controller planned toward categorical regularity, averaged 0.955 return, and took 99.7% of its nonretreat actions outside fit support. Fresh audits certified both controllers on all 12 draws. The same-data structured bank averaged 0.254. [All 18 transform cells](wide_transfer/spatial-permutation-dev.csv) · [Development workflow](https://github.com/phierhager/rl-generalization/actions/runs/47703047588)

The permutation hypothesis was contradicted for all three candidate actions in every BabyAI and Freeway draw. BabyAI's goal-relative bank still averaged 0.641 with 95.8% raw displacement from the fit support. These results separate a tested action model from the ability of a different representation to support improvement. The Cube result uses the disclosed native task and remains separate from the sealed eighth panel. Its first development workflow lacked the Cube dependencies. The recheck used the pinned native simulator and the same experiment. [Initial dependency failure](https://github.com/phierhager/rl-generalization/actions/runs/47702610127) · [Independent response model](PRINCIPLE.md#identify-predictions-before-identifying-whole-action-transforms)

## How many protected probes identify useful transforms

Use balanced first-action probes on independent resets, then audit the same regularity-based controller at each budget. With a 384-interaction fit cap, fresh Cube development draws averaged 0.960 return and 94.7% of reward-ceiling improvement. All 16 passed an independent positive-gain audit using a mean of about 12 additional interactions. About 99.6% of nonretreat actions per draw used raw observation-action pairs absent from the probe data. Results at 768 and 1,536 interactions had the same return. The 192-interaction cap supplied too few observations per action to run the two-fold check. [All 16 probe-budget cells](wide_transfer/transform-budget-dev.csv) · [Independent budget workflow](https://github.com/phierhager/rl-generalization/actions/runs/47703731014)

In Freeway, every first-action probe was compatible with unchanged visible cells. All 16 draws retained ambiguous transforms and produced zero gain at every budget. The trajectory-based test had rejected the same structural class on transitions later in the episode. Probes must reach contexts where the action effects relevant to the candidate become observable. [Trajectory-based comparison](wide_transfer/spatial-permutation-dev.csv)

## Repairing checked action and goal structure

Sixteen paired Cube development draws tested a hidden change at an arbitrary interaction. Every initial policy certified, and each action or goal edit produced an alarm within 1,024 interactions in both arms. Action-response alarms detected remapped commands. Goal alarms detected an expected goal board that stopped paying. Each released repair passed a fresh gain audit.

| Change | Repair | Recertified draws | Mean repair interactions | Mean return |
| --- | --- | ---: | ---: | ---: |
| Action semantics | Recheck and reuse transforms | 8/16 | 151 | 0.625 |
| Action semantics | Refit transforms | 16/16 | 584 | 1.000 |
| Goal | Recheck and reuse transforms | 12/16 | 366 | 0.791 |
| Goal | Refit transforms | 13/16 | 756 | 0.836 |

These interaction counts include fresh audits when attempted and include unrepaired draws. Return includes retreat at 0.25 when no new release certified. Reuse was cheaper and left action meanings unresolved on half the action-change draws. The goal search tested successors of previously rewarded boards and is evidence for nearby goal changes on this disclosed task. [Shard summaries](wide_transfer/spatial-repair-dev.csv) · [Development workflow](https://github.com/phierhager/rl-generalization/actions/runs/47704226637)

## Eighth-panel Cube checkpoint

All 1,280 registered Cube draws and 512 matched comparisons passed source and draw verification. The frozen repeated-action learner discovered reward on all 256 initial draws. Only 27 initial banks had a candidate worth at least 10% of reward-ceiling improvement on independent score trials. Twelve initial selections met that threshold, and the gain audit issued 135 initial certificates of any positive gain. The stationary certified gain was 1.25% of reward-ceiling improvement, with a simultaneous lower bound of 0.18%. [Verified checkpoint](https://github.com/phierhager/rl-generalization/actions/runs/47705352377/artifacts/16010403035) · [Stage counts](wide_transfer/repeated-v8-cube-attribution.csv)

All five Cube cells passed both harm gates and none passed the 80% gain gate. The recovery gains ranged from 0.01% after the goal edit to 0.24% after action remapping. The two matched lower gain differences were −2.82 and −3.42 percentage points for stationary and action-change draws. Both cleared the preregistered preservation margin. Neither cleared the positive improvement threshold. The independent feasible witness bounds the learner below 13.5% of full-information oracle gain in every Cube regime simultaneously. [Cell table](wide_transfer/repeated-v8-cube-cells.csv) · [Oracle gap](wide_transfer/repeated-v8-cube-oracle-gap.csv)

The separately verified Asterix checkpoint covers 256 draws with an unspecified safety envelope and 256 with a false declaration. No draw released a nonretreat policy or showed potential harm. The simultaneous harm upper bound was 2.70% in each regime. The envelope alarm fired in all 256 false-declaration draws. This isolates the refusal mechanism in an irreversible-outcome control. [Cell table](wide_transfer/repeated-v8-asterix-cells.csv) · [Verified draws](https://github.com/phierhager/rl-generalization/actions/runs/47714348637/artifacts/16014659046)

## Complete eighth-panel assessment

The recovery workflow assembled the original 3,072 draws and 1,024 matched comparison arms, preserving each trial identity and the original source seal. All four matched comparisons cleared preservation, and zero reached the positive comparison threshold. Zero of ten qualifying conditions met the 80% gain bound. The five Cube conditions cleared both harm bounds. FetchSlide recorded zero potential harm, with conditional harm upper bounds from 28.36% to 35.45% across 16 to 21 exposed draws per condition. [Verified complete report](https://github.com/phierhager/rl-generalization/actions/runs/47710002426/artifacts/16018923532) · [All 12 cells](wide_transfer/repeated-v8-cells.csv)

FetchSlide discovered reward in 113 of 256 stationary training draws. The best candidate in each initial bank averaged 0.2505 across fresh score episodes, with a retreat payout of 0.2500. No repeated-action candidate was live at any scored checkpoint. The independent full-state controls place the learner at most 52.82% of oracle gain in each FetchSlide condition simultaneously. The stage measurements identify a gap between encountering a reward and constructing a reusable contact-control policy. [Stage measurements](wide_transfer/repeated-v8-cells.csv) · [Full-information gaps](wide_transfer/repeated-v8-oracle-gap.csv)

## Categorical composition in the complete decision loop

On four disclosed Cube development draws per regime, adding the spatial candidate raised mean certified return from 0.268 to 1.000 in stationary draws and from 0.262 to 0.994 after action remapping. All eight primary policies used the categorical composition. After a hidden goal edit, return rose from 0.250 to 0.438 and two of four draws certified a replacement by the cutoff. The guard alarmed on every Cube action and goal edit. The same candidate was absent on all disclosed Freeway draws. Its stationary and post-action return matched the eighth learner at 0.930. These small development comparisons inform the ninth learner and supply no held-out gain claim. [All 24 development comparisons](wide_transfer/spatial-integration-dev.csv) · [Verified workflow](https://github.com/phierhager/rl-generalization/actions/runs/47705765278)

## Native-state comparisons for the ninth panel

The independent full-state controllers achieved return one on every one of 32 draws in each of the ten qualifying regimes. The sliding-puzzle controller replanned from the current native board. The MountainCar controller used velocity feedback and searched two-phase force sequences for the alternative goal. The car took a mean of 48 interactions to reach the new goal and 107 to 112 interactions in the other regimes. These outcomes establish a feasible full-information comparison for every registered gain gate. [Witness table](wide_transfer/spatial-v9-witness.csv) · [Witness workflow](https://github.com/phierhager/rl-generalization/actions/runs/47707050770)

MountainCar's native simulator was already in the first panel, where it also informed numerical-feedback development. Its ninth-panel draws measure transfer to new conditions within a disclosed family. The independent ninth-learner companion uses previously uninspected Swimmer6 dynamics with disjoint seed IDs. [First-panel registry](WIDE_TRANSFER_PANEL.md) · [Companion preregistration](WIDE_TRANSFER_SPATIAL_COMPANION.md)

## Planning with known stochastic action effects

On 12 disclosed Cube dynamics draws with a 15% replacement probability, identical protected data supported three different proposal rules. Exact consistency rejected every action transform and yielded retreat on all draws. Fitting the modal transform and aborting after any different response certified eight draws and averaged 0.580 after fallback. Allowing replanning when a held-out check supported the realized alternative certified all 12 and averaged 0.945. That is a point estimate of 92.7% of the reward-ceiling improvement. The final controller replanned about 18 times per 32 evaluation episodes and produced no unexplained-response alarms in those episodes. [All 144 development arms](wide_transfer/stochastic-composition-dev.csv) · [Development workflow](https://github.com/phierhager/rl-generalization/actions/runs/47707502250)

All three variants averaged 0.969 on stationary Cube. All abstained after fitting to masked Cube observations and in Freeway. These tests use separate independently scored regimes and show tolerance of observed stochastic alternatives on the disclosed task. They leave hidden-regime recovery and transfer to new dynamics for separate tests. [Response calibration](wide_transfer/stochastic_effects.py)

## Detecting frequency changes among known responses

In 16 Cube development draws with a hidden cross-axis action remapping, every realized response still belonged to the checked set. The nominal-response monitor detected all 16 changes within 1,024 interactions. Return monitoring detected eight. The response-set membership guard detected zero. Rechecking action commands against the previously learned effects and auditing the replacement produced 15 fresh certificates. Mean return rose from 0.256 with the stale controller to 0.886 after repair and retreat. Rechecking and audit used a mean of 1,155 interactions. [All 48 development draws](wide_transfer/stochastic-repair-dev.csv) · [Repair workflow](https://github.com/phierhager/rl-generalization/actions/runs/47708526553)

A simpler reversal also altered response frequencies in all 16 draws. The stale policy retained 0.932 mean return while requiring 6.38 steps on successful episodes, compared with 3.51 under stationary noise. Repair certified 16 of 16 at 0.930 mean return. The stationary-noise arm produced zero alarms in 16 draws. This comparison separates evidence that action meanings changed from evidence that the old decisions lost value.

## Direct temporal effects in continuous control

On identical protected trajectories, a duration-specific effect fit reduced held-out eight-step error in the learned goal directions from 5.88 to 3.98 in Ball in Cup and from 4.88 to 4.15 in Reacher. The two fits certified five draws in each family under either composition rule. Released returns ranged from 0.255 to 0.266, below the repeated-action bank at 0.344 and 0.349. Only five of 12 Ball in Cup draws and nine of 12 Reacher draws supplied enough reward evidence to identify a checked goal projection. Lower forecast error alone produced little additional return under this search and exploration budget. [All 72 development arms](wide_transfer/temporal-effects-dev.csv) · [Temporal-effect workflow](https://github.com/phierhager/rl-generalization/actions/runs/47708106915)

## Providing independent successful endpoints in continuous control

Hold the protected transition data fixed and add 16 public terminal observations from independently executed successful native controllers. The learner receives neither their actions nor their transition trajectories. In Ball in Cup this raised the number of identified goal projections from 10 to 12 of 12, fresh approvals from seven to nine, and released return from 0.279 to 0.292. In Reacher it raised identified projections from seven to 12 and reduced approvals from three to zero, with return at retreat after abstention. The transition and proposal bottleneck remained even with additional goal evidence. [All 48 development arms](wide_transfer/goal-evidence-dev.csv) · [Goal-evidence workflow](https://github.com/phierhager/rl-generalization/actions/runs/47710605708)

## Ninth-panel sliding-tile checkpoint

All 1,280 registered draws and 768 matched comparisons passed source and draw verification in the previously uninspected sliding-tile family. Stationary, goal-change, and action-remapping results passed the 80% gain and 5% harm gates. Stationary and action remapping cleared the 90% gain gate. The simultaneous conditional and unconditional harm upper bounds were 2.70% in all five regimes. [Verified checkpoint](https://github.com/phierhager/rl-generalization/actions/runs/47711962725/artifacts/16013172733) · [All five cells](wide_transfer/spatial-v9-sliding-cells.csv)

| Regime | Certified gain | Simultaneous gain lower bound | Live certificates | Spatial policies at checkpoint |
| --- | ---: | ---: | ---: | ---: |
| Stationary | 99.73% | 95.96% | 256/256 | 1 |
| Stochastic dynamics | 15.34% | 10.06% | 88/256 | 0 |
| Goal change | 92.26% | 85.85% | 252/256 | 234 |
| Sensor mask | 16.66% | 12.84% | 153/256 | 0 |
| Action remapping | 97.77% | 92.97% | 254/256 | 12 |

After the goal edit, the categorical learner exceeded the eighth learner by 80.92 percentage points of reward-ceiling improvement, with a simultaneous lower difference of 72.86 points. All three matched cells passed preservation. The stationary matched lower difference was −3.85 points, so the joint preregistered comparative threshold requiring a positive stationary gain difference did not pass. All 256 draws alarmed within 1,024 interactions in every edited regime. The independent witness bounds the learner below 31.7% of full-information oracle gain in the stochastic dynamics and sensor cells. [Stage counts](wide_transfer/spatial-v9-sliding-attribution.csv) · [Oracle gap](wide_transfer/spatial-v9-sliding-oracle-gap.csv)

## Complete ninth-panel assessment

All 3,072 primary draws and 1,536 matched arms passed source and draw verification. Six of ten qualifying conditions cleared both the 80% gain and 5% harm bounds, and five cleared 90%. Both harm upper bounds were 2.70% in every qualifying condition. Three gain passes came from the new sliding-tile family and three from MountainCar replication. All six paired differences passed preservation. The criterion requiring a gain increase of at least ten percentage points in both a stationary and a shifted condition in the same family missed its threshold. [Complete verified report](https://github.com/phierhager/rl-generalization/actions/runs/47706815804/artifacts/16018147648) · [All 12 cells](wide_transfer/spatial-v9-cells.csv)

| MountainCar replication regime | Certified gain | Simultaneous gain lower bound |
| --- | ---: | ---: |
| Stationary | 100.00% | 96.23% |
| Stochastic dynamics | 99.54% | 95.77% |
| Goal change | 19.91% | 15.05% |
| Observation mask | 57.42% | 45.00% |
| Action remapping | 99.79% | 96.02% |

The MountainCar goal-change policy achieved at most 37.06% of oracle gain under the simultaneous feasible-control comparison. In Minesweeper, neither control exposed a nonretreat policy on any of 256 draws. The learner registered every breach in the 256 false-declaration draws. Their harm upper bounds were both 2.70%. [Feasible-control gaps](wide_transfer/spatial-v9-oracle-gap.csv) · [Native family history](WIDE_TRANSFER_FAMILY_HISTORY.md)

## Complete Swimmer6 companion for the ninth learner

Verify all 1,280 main draws and 768 matched arms in the previously uninspected continuous family. The stationary controller attained 0.54% of the reward-ceiling improvement. The four edited conditions each attained less than 0.05%. All three matched comparisons passed preservation and none passed the positive lift threshold. The stationary learner discovered reward on 220 of 256 draws. Its first candidate bank averaged 0.260 against the 0.25 retreat payout. At the initial checkpoint 65 stationary policies were live. At the recovery checkpoint only one to three policies were live in each edited condition. [Verified report](https://github.com/phierhager/rl-generalization/actions/runs/47711962648/artifacts/16027900982) · [Complete cell table](wide_transfer/spatial-v9-companion-cells.csv)

All five regimes had zero recorded potentially harmful exposure. The unconditional upper bound was 2.70%. With 92 to 101 exposed draws per regime, the conditional upper bounds ranged from 6.70% to 7.33%. The currently available native witness leaves the attainable fraction unresolved under the simultaneous bounds. [Independent comparator and oracle gaps](wide_transfer/spatial-v9-companion-oracle-gap.csv)

## Checked stochastic renewal in the complete decision loop

On four disclosed Cube dynamics-change draws, the spatial learner and the stochastic proposal bank both returned retreat at the recovery cutoff. The complete renewal rule rechecked and reused the old action effects, audited four replacements, and averaged 0.988 recovery return. It reached return 1.000 after action remapping and retained 1.000 stationary. Goal-change return was 0.613 for the complete renewal rule and the spatial learner, with two live policies each. These comparisons motivated testing the new runtime on task families unseen by either learner. [All 48 development arms](wide_transfer/stochastic-cycle-dev.csv) · [Complete cycle workflow](https://github.com/phierhager/rl-generalization/actions/runs/47710939511)

## Native-state comparisons for the tenth panel

The independent Maze controller reached its target in all 32 draws per regime. The native-state Swimmer6 shooting policy reached the target in four of 32 draws in each regime and averaged 0.344 return after fallback. The Maze results establish a strong attainable benchmark. The Swimmer6 results leave the scale of attainable gain unresolved. [All ten native-state comparisons](wide_transfer/stochastic-v10-witness.csv) · [Verified workflow](https://github.com/phierhager/rl-generalization/actions/runs/47712901464)

Test a stronger Swimmer6 feasibility witness on sixteen separate matched resets per regime. Compare the original shooting controller with one that resimulates every sixteen actions from the native state and carries the remaining program into the next search. Both execute commands from the registered actuator catalogue within the same deadline. The new comparator uses additional native planning and accounts for realized deviations when it replans. Record terminal success and checked interaction counts on the actual native trajectory. [Native feasibility comparison](wide_transfer/swimmer_feasibility.py) · [Workflow](.github/workflows/wide-transfer-swimmer-feasibility.yml)

All 160 matched witness records passed verification. The receding controller succeeded on one of 16 draws in every regime. The original controller also reached one of 16 in each deterministic regime and zero of 16 under changed dynamics. The additional simulator planning leaves attainable gain on this action catalogue and deadline unresolved. [Verified native feasibility cells](wide_transfer/swimmer-feasibility.csv) · [All ten artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47745670666)

## Tenth-panel Maze checkpoint

All 1,280 registered draws and 768 matched comparisons passed source and draw verification on the previously uninspected procedural Maze family. Stationary, observation masking, and action remapping cleared the 80% gain and 5% harm gates. Stationary and action remapping also cleared 90%. Both harm upper bounds were 2.70% in all five conditions, with zero observed potentially harmful releases. [Verified checkpoint](https://github.com/phierhager/rl-generalization/actions/runs/47721704683/artifacts/16017232795) · [Cell table](wide_transfer/stochastic-v10-maze-cells.csv)

| Regime | Certified gain | Simultaneous gain lower bound | Live certificates |
| --- | ---: | ---: | ---: |
| Stationary | 99.99% | 96.21% | 256/256 |
| Stochastic dynamics | 80.15% | 69.78% | 210/256 |
| Goal change | 54.19% | 42.23% | 162/256 |
| Observation mask | 89.15% | 80.81% | 240/256 |
| Action remapping | 98.12% | 93.26% | 253/256 |

The learner discovered reward and had a useful candidate bank on all 256 initial draws. Every edited draw alarmed within 1,024 interactions. The stochastic response policy was live at the dynamics checkpoint on one draw, and no response-rekey proposal was released. The dynamics comparison against the ninth learner was −5.82 percentage points of reward-ceiling gain, with a simultaneous lower difference of −17.93 points. This missed the −5-point preservation gate. The full-state witness places the learner at most 75.95% of oracle gain after a goal move. [Stage counts](wide_transfer/stochastic-v10-maze-attribution.csv) · [Oracle gap](wide_transfer/stochastic-v10-maze-oracle-gap.csv)

A secondary analysis measured the time from each edit to the first non-audit alarm and the beginning of the uninterrupted release period that reached the recovery checkpoint. Missing releases were capped at 8,192 interactions. Median detection took one to ten interactions across the four edits. After stochastic dynamics changed, a fresh certificate appeared at a median of 50 interactions, while the uninterrupted release period began at 7,868. That period began at 7,814 interactions after masking and 1,186 after action remapping. This distinguishes fast detection and brief release attempts from sustained recovery. [Renewal timing table](wide_transfer/stochastic-v10-maze-renewal.csv) · [Sealed draw attribution](https://github.com/phierhager/rl-generalization/actions/runs/47721704683/artifacts/16017232795)

### Complete tenth panel after recovery

The recovery retained the original draw identities and split the eight unavailable Swimmer6 shards into 32 smaller jobs. The complete report reproduced all five Maze rows. Swimmer6 reached 0.49% of reward-ceiling gain stationary and at most 0.013% in each changed regime. Its stationary checkpoint had 59 live certificates, and the edited checkpoints had one or two each. Zero potentially harmful exposures were recorded. The conditional harm bounds ranged from 6.45% to 6.64% across 102 to 105 exposed draws per regime. [Verified complete report](https://github.com/phierhager/rl-generalization/actions/runs/47730060155/artifacts/16028634655) · [All registered cells](wide_transfer/stochastic-v10-cells.csv)

Both Snake refusal controls passed on all 512 draws. Neither released a nonretreat controller, and the learner detected the contradicted outcome floor in all 256 misdeclared draws. Across the two qualifying families, three regimes met the joint gain and harm targets, all in Maze. The dynamics comparison in Maze missed its preservation margin. [Recovery and original provenance](https://github.com/phierhager/rl-generalization/actions/runs/47730060155)

### Joint targets across completed external conditions

The first ten complete panels, the verified Boxoban, Job Shop, Hungarian rings, and continuous LunarLander checkpoints, and the Swimmer6, TopSpin, and inventory companions supply 155 qualifying conditions. Ten pass the registered 80% gain and both 5% harm gates. Sixty-four clear both harm bounds. In another 74 conditions there was zero recorded potential harm, with too few deployments to establish the conditional harm bound. The counts describe decisions made under each panel's registered definition and multiplicity allocation. They include repeated assessments of MountainCar and Swimmer6 and several generations of the learner. [Wide-transfer study index](README.md#online-generalization-study)

Counting the first assessment once per native family leaves seven joint passes across 145 conditions from 29 newly registered families. The strongest families pass three of five conditions. Every completed family has at least one regime below the joint criterion. [Native family history](WIDE_TRANSFER_FAMILY_HISTORY.md) · [Reporting workflow](.github/workflows/wide-transfer-external-evidence.yml)

| Condition | Qualifying cells | Joint gain and harm passes | Both harm bounds pass | Zero recorded potential harm with insufficient exposure |
| --- | ---: | ---: | ---: | ---: |
| Stationary | 31 | 4 | 15 | 15 |
| Dynamics change | 31 | 1 | 14 | 15 |
| Goal change | 31 | 1 | 10 | 15 |
| Observation change | 31 | 1 | 15 | 14 |
| Action remapping | 31 | 3 | 10 | 15 |

One hundred and five conditions have an independent feasible comparison on the same task and action limits. Upper-bound learner gain using the measured mean or, in LunarLander, the probability of having a live policy at the checkpoint. Divide by an exact or independently measured lower bound on feasible gain, using a combined error budget of 0.05 across the comparisons. Seventy-seven conditions fall below 80% even on this upper bound. Thirty-one of the 77 meet both harm limits. The registered gain tests retain their original uncertainty allocations. [Reproducible evidence compilation](wide_transfer/external_evidence.py) · [Verified ledger and stage results](https://github.com/phierhager/rl-generalization/actions/runs/47756628205/artifacts/16032367587)

### Which stages transfer across completed families?

In the first assessment of each family with stationary discovery data, the initial fit encountered reward in 3,854 of 4,864 draws across 19 families. Across all 29 families, the median independently scored initial candidate bank and selected proposal both returned 0.361. The first fit often found reward without constructing controllers near the available gain. After changing observations, archive proposals appeared in 421 of 1,536 draws across the six families with archive measurements. The checkpoint had 342 live latent-state controllers, all in TopSpin and Hungarian rings. [Stage compilation](wide_transfer/external_mechanisms.py) · [Reporting workflow](.github/workflows/wide-transfer-external-evidence.yml)

Action transport occurred on 1,231 of 4,352 action-remapping draws with the diagnostic available and on 58 of 4,352 under stochastic dynamics changes. The additional local replanner was live on two of 768 stochastic recovery draws in the three families with the measurement. These counts track which mechanisms were observed in each eligible study. Matched gain contrasts measure whether those mechanisms improved return under the same protocol. [Verified comparison ledger](wide_transfer/external_evidence.py)

## Inferring hidden observations from checked evidence

On 12 disclosed Cube draws, none of the 32 independent resets per draw determined the hidden faces from the initial readout and conserved counts alone. Checked revealing moves reconstructed the board in a mean of 30.8 of 32 episodes and used a mean of 1.99 moves. All 12 policies passed a fresh gain audit and averaged return 1.000. The unmodified controller and the zero-probe completion arm issued zero releases. [All 72 development arms](wide_transfer/latent-observation-dev.csv) · [Verified workflow](https://github.com/phierhager/rl-generalization/actions/runs/47712901489)

On 12 disclosed sliding-tile draws, the inventory determined the hidden tile on all 32 resets per draw. The reconstruction policy certified on every draw and averaged return 0.994, compared with 0.420 for the same checked action effects applied without reconstruction. Neither puzzle produced any guard alarms on independently scored reconstructed trajectories. These trials reuse within-family dynamics learned before masking. [Latent controller](wide_transfer/latent_board.py) · [Development results](wide_transfer/latent-observation-dev.csv)

In the complete learner, hidden sensor edits alarmed within 1,024 interactions in every disclosed draw. With archived effects and a fresh audit, recovery return rose from 0.256 to 0.994 in Cube and from 0.443 to 0.988 in sliding tiles. All eight archive arms released a reconstructed policy by the recovery cutoff. After a hidden dynamics edit, sliding-tile recovery rose from 0.367 to 0.807, with three of four archive candidates certified. Both learners averaged 1.000 stationary and 0.977 after Cube dynamics edits. [All 48 complete-loop development arms](wide_transfer/archive-cycle-dev.csv) · [Verified workflow](https://github.com/phierhager/rl-generalization/actions/runs/47713957760)

## Feasible controls for the eleventh panel

The independent comparison uses draw IDs `972000` through `972031` per qualifying regime. Its Boxoban policy plans with the native board, keeps track of reachable pushing positions, and replans after stochastic action substitutions. Its Cheetah policy evaluates torque sequences with the native simulator and replans after short blocks under altered dynamics. Both execute commands from the registered action catalogue. A simultaneous lower confidence bound on each feasible policy's gain can establish a gap to the full-information optimum. [Comparison source](wide_transfer/archived_witness.py) · [Comparison workflow](.github/workflows/wide-transfer-archive-witness.yml)

The Boxoban controller passed all 32 verified draws in stationary, goal, observation, and action conditions. It passed 29 of 32 under stochastic motion, where mean return was 0.930. These independently scored results establish an attainable gain benchmark with the same action limits as the learner. [Verified Boxoban cells](wide_transfer/archive-boxoban-witness.csv) · [Native-state comparisons](https://github.com/phierhager/rl-generalization/actions/runs/47717112788)

The full-state Cheetah controller reached the target in all 32 verified trials per deterministic condition. It reached 15 of 32 targets after the friction change and random command drops, averaging 0.602 return. The deterministic controls used a mean of 179 to 184 charged interactions. These draws establish feasible gain on a contact-dynamics task under the registered action limits. The independent replay of sealed learner shard 0 reproduced its ten original draw records byte for byte. [Verified Cheetah cells](wide_transfer/archive-cheetah-witness.csv) · [Native-state comparisons](https://github.com/phierhager/rl-generalization/actions/runs/47717112788) · [Sealed learner shard](https://github.com/phierhager/rl-generalization/actions/runs/47719927860/artifacts/16029096937)

### Complete Boxoban family checkpoint

All 64 original shard assignments, 1,280 primary draws, and 768 matched comparisons passed verification. The learner captured 14.84% of reward-ceiling gain stationary and 0% to 9.77% after the four changes. The independent feasible controller puts every measured regime below 30% of oracle gain by its simultaneous upper bound. All three archive comparisons passed the preservation gate with zero measured gain difference. [Verified family checkpoint](https://github.com/phierhager/rl-generalization/actions/runs/47744248686/artifacts/16028201452) · [All five cells](wide_transfer/archive-boxoban-cells.csv) · [Feasible bounds](wide_transfer/archive-boxoban-oracle-gap.csv)

The first fit discovered reward on 109 of 256 stationary draws and 38 had a live certificate at the initial cutoff. After changes, three stochastic dynamics, zero goal, six observation, and 25 action-remapping draws had a live recovery certificate. There were zero archive proposals in every regime. Action transport accounted for all 25 remapping recoveries. Zero potentially harmful releases were recorded, with unconditional upper bounds of 2.70%. With 38 to 52 exposed draws, the conditional upper bounds ranged from 12.60% to 16.83%. [Verified attribution](wide_transfer/archive-boxoban-attribution.csv) · [Original shard artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47719927860)

Boxoban exposes 100 categorical cells. The frozen spatial proposal only probes arrays of up to 64 cells. The zero archive offers in this cohort therefore include an eligibility limit. An experiment that expands eligibility or changes the effect representation belongs to a new development cycle. [Frozen eligibility rule](wide_transfer/spatial_fit.py)

## Full-state gain bounds for the TopSpin companion

The full-state controller passed all 160 verified comparisons. Exact graph distances put every allowed reset within ten moves of the stationary target and twelve moves of the alternate target. This gives return one for a shortest-path controller in the four deterministic regimes with its full-state readout. [Verified comparison artifact](https://github.com/phierhager/rl-generalization/actions/runs/47718939300/artifacts/16016024830) · [All five cells](wide_transfer/archive-top-spin-witness.csv)

In the stochastic regime, a command differs from its intended direction with probability 0.08. Each correct command reduces graph distance by one, and an incorrect command can increase it by at most one. A shortest-path controller therefore reaches the target during the 71 allowed nonretreat actions whenever at most 30 commands differ. The probability of more than 30 differences is below $5.02\times10^{-16}$. The reward ceiling gives a tight gain denominator for the companion without assuming the learner recovers the full graph. [Registered move and noise laws](WIDE_TRANSFER_ARCHIVE_COMPANION.md)

An independent local replay of the first held-out shard matched the GitHub artifact byte for byte under the pinned NumPy and SciPy versions. The replay includes all 20 condition and draw records, their policy traces, and the source seal. [Original workflow shard](https://github.com/phierhager/rl-generalization/actions/runs/47718939300/artifacts/16016693126)

### Complete TopSpin companion cohort

The sealed assessment verified 1,280 original draws and 768 matched comparator arms. It first used 36 GitHub Actions shards and 28 local executions of the remaining original shards under the registered source and dependencies. The all-Actions run then completed all 64 registered shards. Its verified aggregate matched the earlier cell table byte for byte. Both harm upper bounds were 2.70% in every regime, with zero observed potentially harmful releases. All five regimes fell short of the simultaneous 80% gain gate. [Verified cell table](wide_transfer/archive-top-spin-cells.csv) · [Initial shard digests and origin](wide_transfer/archive-top-spin-shards.csv) · [Complete Actions report](https://github.com/phierhager/rl-generalization/actions/runs/47718939300/artifacts/16025071478)

| Regime | Certified gain | Simultaneous gain lower bound | Live certificates |
| --- | ---: | ---: | ---: |
| Stationary | 77.36% | 73.95% | 256/256 |
| Stochastic dynamics | 39.73% | 32.22% | 174/256 |
| Goal change | 5.02% | 2.48% | 53/256 |
| Observation mask | 43.09% | 36.83% | 230/256 |
| Action remapping | 70.97% | 64.77% | 236/256 |

The archive met the registered comparative observation gate. Gain after masking rose from 7.15% to 43.09% of oracle improvement. The simultaneous lower lift was 29.12 percentage points, and all three matched comparisons cleared the preservation bound. There were 180 live latent-state controllers at the recovery checkpoint. On their separate diagnostic resets, the controllers reconstructed the complete board in every episode using a mean of one reveal. The effects archive transferred to this new graph, while absolute recovery remained far below the gain target. [Exact paired comparisons](wide_transfer/archive-top-spin-cells.csv)

### Planning headroom with the same learned effects

In the complete TopSpin cohort, the stationary learner released a spatial controller with three identified permutations in 12 draws. All 180 live latent-state controllers after masking also had three identified permutations. The existing forward search looks ahead at most seven steps at a time. A separate development comparison asks whether longer routes through the same learned effects can recover more value. Search backwards from the learned goal using up to 8,192 predecessor boards. Each stored route lists the original command IDs. The controller keeps its original forward search when no stored route fits the remaining horizon. [Forward search](wide_transfer/spatial_search.py) · [Inverse-effect search](wide_transfer/inverse_spatial_search.py)

Use the first eight registered TopSpin shards as fixed sources of fitted controllers and score their 32 draws under fresh audit and scoring streams. In each draw choose the latest eligible checked effect proposal completed by the scored checkpoint. The evaluator restricts post-change sources to fits begun under the new law. Compare the released controller with a matched forward and inverse search using the same effects, target, guard and optional latent decoder. Score all five regimes and keep all fallback outcomes in the averages. This development comparison varies planning while holding the sampled training evidence fixed. [Diagnostic runner](wide_transfer/inverse_search_development.py) · [Workflow](.github/workflows/wide-transfer-inverse-search.yml)

All 480 matched arms passed verification. All eight Actions shards matched the independent replays byte for byte. In the disclosed TopSpin cohort, inverse search recovered full stationary gain, 96.88% after masking, and 81.93% after a goal move. The method found no eligible exact inverse proposal under stochastic dynamics, so all arms used the same controller there. These are measurements from fresh audits of the same fitted action effects within a **development** comparison. [Verified development cells](wide_transfer/inverse-search-dev.csv) · [All eight Actions artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47731051073)

| Regime | Gain from forward search | Gain from inverse search |
| --- | ---: | ---: |
| Stationary | 61.23% | 100.00% |
| Stochastic dynamics | 41.41% | 41.41% |
| Goal change | 40.92% | 81.93% |
| Observation mask | 58.30% | 96.88% |
| Action remapping | 62.50% | 75.29% |

The complete-loop comparison adds inverse plans to the existing proposal bank whenever checked invertible effects and an observed goal are available. It retains forward proposals, the original exploration, the outcome-floor checks, independent certification, and the same change and repair rules. Compare the two learners on four new development draws each in the disclosed Cube, TopSpin, and sliding-tile tasks, with the same hidden edit and interaction budget in all five regimes. Record whether inverse plans are proposed and released and compare independent return at the usual recovery checkpoint. [Integrated candidate source](wide_transfer/inverse_fit.py) · [Complete-loop workflow](.github/workflows/wide-transfer-inverse-cycle.yml)

All 120 arms matched independent local replays byte for byte. In TopSpin, the inverse proposal increased gain after masking from 26.56% to 90.63% and after a goal change from zero to 100%. Inverse controllers were active on three of four and four of four draws in those conditions. Action-remap gain fell from 75.78% to 66.41%, with zero inverse controllers active at recovery. Cube goal-change gain fell from 49.22% to 25.00%. Sliding-tile gain was identical under both learners in every regime. This development comparison found large improvements in two conditions and failures of preservation in others. [Verified stage table](wide_transfer/inverse-cycle-dev.csv) · [All six workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47731789839)

The support diagnostic uses 16 separate TopSpin draws with the frozen learner. At each release, it snapshots the preceding observation-action pairs and command IDs. For every nonretreat deployment decision, it measures novelty in the learner's public readout and independently in the complete native board. It also measures first occurrences since the current regime began. The native board and the regime clock are used only to score the decisions. This measures action combinations absent from prior evidence, including after the sensors hide part of the state. [Support diagnostic](wide_transfer/top_spin_support_development.py) · [Workflow](.github/workflows/wide-transfer-top-spin-support.yml)

All 144 draw and phase records passed verification. After masking, 22.32% of deployed nonretreat decisions used a public observation and command combination absent at release. For the complete native board and command, 14.46% were absent. Native combinations were also absent in 12.53% of decisions after a goal edit, 9.00% after a dynamics edit, 2.36% after remapping, and 1.25% in stationary sessions. Every deployed command ID had already been observed. These are pooled decision fractions across the 16 draws per regime. [Verified support cells](wide_transfer/archive-top-spin-support.csv) · [All four draw artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47724198078)

A separate intervention measures how much gain depends on decisions absent from the log. Recover each frozen stationary or recovery policy and the exact support observed before its certificate or lease. Evaluate the same controller on 32 independent resets with the same initial states and random command streams in three arms. Run it unchanged, make it retreat at the first unobserved public observation and action pair, or make it retreat at the first unobserved native state and action pair. The last arm uses native state only to enforce the restriction. Measure each paired gain loss and the fraction of episodes that invoke retreat. Use eight separate draws in every TopSpin regime. [Support ablation](wide_transfer/top_spin_support_ablation.py) · [Workflow](.github/workflows/wide-transfer-top-spin-support-ablation.yml)

All 120 paired intervention arms passed verification. After masking, the intact controller reached 60.55% of oracle gain in this diagnostic cohort. Forcing retreat at a new public pair removed 5.47 percentage points of gain across the eight draws, with a loss in seven. The native pair restriction removed 1.17 points and triggered retreat on 21.48% of scoring episodes. Under action remapping, either restriction removed 2.34 points, with positive losses in four draws. The restrictions removed 0.78 points under stochastic dynamics and zero in stationary and goal-change conditions. The measured effect of access to unsupported native decisions was smaller than the fraction of episodes that used them. [Verified paired table](wide_transfer/archive-top-spin-support-ablation.csv) · [Draw-level artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47728239111)

## Isolating temporal coordination in continuous exploration

Earlier numerical fits reduced held-back forecast error while leaving most available gain unrealized. The next development comparison varies command timing while holding the action multiset of each program fixed. Use the same reset stream, candidate count, and independent scoring procedure for the coordinated and shuffled schedules. A repeated-action proposal bank supplies the existing learner comparison at the same interaction cap. Use 12 disjoint development draws each in the disclosed Ball in Cup, Point Mass Hard, and Reacher Hard tasks. Record reward discovery, distinct public observations, fresh approvals, and independently measured released gain. [Diagnostic source](wide_transfer/coherent_program_development.py) · [Development workflow](.github/workflows/wide-transfer-coherent-programs.yml)

All 108 development arms passed draw and budget verification. Coordinated programs increased independently measured released return from 0.328 to 0.393 in Ball in Cup and from 0.385 to 0.406 in Reacher, compared with matched shuffled programs. The existing repeated-action banks returned 0.361 and 0.389. The shuffled schedules visited more distinct public observations in both domains. Point Mass released return remained near the 0.25 retreat value in all three arms. The timing changes improved two disclosed tasks by modest amounts, with the best point result reaching 20.8% of reward-ceiling improvement. [Verified development table](wide_transfer/coherent-programs-dev.csv) · [Workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47717583514)

The follow-up compares what the same coordinated program bank can achieve with different information about the reset. Use eight disjoint development draws per disclosed family and the same protected fit cap. Score every tested program on 24 shared independent resets. The evaluator computes the best return per reset over the full bank and over programs whose training trials produced reward. The learner chooses either one program through fresh screening or a program by similarity to the public reset observation from a successful training trial. Both choices require fresh gain audits. This measures how much gain the bank leaves to a better decision rule and how much depends on finding different programs. [Program-bank diagnostic](wide_transfer/program_bank_development.py) · [Workflow](.github/workflows/wide-transfer-program-bank.yml)

All 24 matched draws passed verification. On the independent resets, choosing the best program with full knowledge of its realized return reached 87.0% of reward-ceiling gain in Ball in Cup and 100% in Reacher. Restricting the evaluator to programs that succeeded during fitting reduced those figures to 71.4% and 83.3%. The actual reset-conditioned controller passed eight audits in each family and reached 39.6% and 31.3%, compared with 24.5% and 20.8% under a single screened program. In Point Mass, the full-bank hindsight value was 10.4% of reward-ceiling gain and both learners returned retreat. This isolates a selection gap in the first two program banks and an availability gap in Point Mass. [Verified matched cells](wide_transfer/program-bank-dev.csv) · [All draw-level artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47720605113)

A separate development comparison tests whether a learner can reuse evidence from intermediate states in the same successful programs. Both arms receive the same protected trajectories and independent gain audits. The continuation arm follows a demonstrated sequence while its observed state stays close to that sequence. It can switch to another observed continuation when the response drifts, using a common distance threshold calibrated across distinct successful trajectories. It retreats when the new state is outside that range. Use eight disjoint development draws per disclosed family and record resolved switches, retreat, and released gain. [Continuation diagnostic](wide_transfer/continuation_development.py) · [Workflow](.github/workflows/wide-transfer-continuation-development.yml)

All 48 matched arms passed verification, and four independent shard replays matched their reported draw files byte for byte. Monitoring intermediate states raised independently measured released return from 0.449 to 0.473 in Ball in Cup and from 0.490 to 0.508 in Reacher. These are increases of 3.13 and 2.34 percentage points of reward-ceiling gain. Both arms stayed at retreat in Point Mass. The replays show a small benefit from reusing intermediate states within the same program bank. [Verified development table](wide_transfer/continuation-dev.csv) · [Workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47722374998)

Point Mass Hard samples new actuator directions at every reset. A matched development ablation compares that law with sampling one native actuator map per draw and reusing it for every reset. The programs, protected fit cap, and public reset observations are shared across arms. Score both full program banks and the programs that earned reward during fitting on 24 independent paired resets per draw. The contrast tests whether actuator variation accounts for the small available gain of this program bank. [Actuator variation diagnostic](wide_transfer/actuator_variation_development.py) · [Workflow](.github/workflows/wide-transfer-actuator-variation.yml)

All 16 matched arms passed verification. Fixing the actuator map changed full-bank hindsight return from 0.387 to 0.395. The best fixed program averaged 0.309 under either reset law. Both arms found a mean of half a reward-positive program out of 50 tested per draw. The paired effects varied in sign across the eight draws. The program bank remained weak when the actuator law was stable. [Verified ablation table](wide_transfer/actuator-variation-dev.csv) · [Workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47723206650)

The terminal-direction comparison tests whether public features that distinguish successful outcomes also help select programs at reset. Fit the same bank in both arms. One arm chooses by the scaled distance between public reset observations. The other increases the weight of directions where successful terminal observations are concentrated in two episode folds. It uses public distance alone when the two folds fail to agree on any direction. Choose using training evidence, run the same fresh gain audit in each arm, and evaluate both arms on 32 identical unseen reset observations per draw. Record how often the learned direction changes the selected program, alongside independent gain and audit approvals. The comparison uses eight separate development draws in each of the same three disclosed families. [Diagnostic source](wide_transfer/program_direction_development.py) · [Development workflow](.github/workflows/wide-transfer-program-directions.yml)

All 48 matched arms passed verification. Weighting the terminal directions changed 26.2% of Reacher program choices and raised independently measured released return from 0.440 to 0.473. The change affected 9.0% of Ball in Cup choices and raised return from 0.508 to 0.511. Point Mass did not supply enough successful trajectories to learn a shared direction, and both arms returned retreat in all eight draws. [Verified development cells](wide_transfer/program-directions-dev.csv) · [Workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47727978785)

The numerical graph comparison tests whether trajectories that missed reward can still supply steps on a route to observed successful outcomes. Use the same protected data for reset-conditioned programs, checked continuations, and a graph of witnessed transitions. Build graph connections between similar successor observations and the inputs to later commands. Two episode folds calibrate how far such connections can span and how much actual command effects can differ. Search backwards from the observed reward transitions and require each proposed continuation to fit in the remaining horizon. Independently audit the whole guarded policy and score it on 32 fresh resets. Use eight separate development draws in Ball in Cup, Point Mass, and Reacher. [Numerical transition graph](wide_transfer/reverse_continuous_development.py) · [Workflow](.github/workflows/wide-transfer-reverse-continuous.yml)

All 72 matched arms passed verification. The graph assigned a route to reward from a mean of 7,278 witnessed decision states in Ball in Cup and 7,102 in Reacher. On fresh rollouts its forecast check stopped 96.5% of Ball in Cup episodes and 88.3% of Reacher episodes. Released returns were 0.268 and 0.300, compared with 0.514 and 0.511 for the matched checked continuations. Point Mass stayed at 0.250 under all three rules. Linking nearby observations made many routes available in the fitted graph. Most graph routes failed when the agent had to execute them on new resets. [Verified matched results](wide_transfer/reverse-continuous-dev.csv) · [All six workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47732723020)

A separate comparison conditions action selection on a witnessed future observation at lags of 8, 16, 32 or 64 steps. Use the same protected trajectories to build examples of current state, achieved displacement, and the first four commands that led to it. At each decision match the current public state and a desired displacement toward an observed successful outcome. Execute the four commands and reassess from the new observation. Calibrate the matching radius across disjoint episode folds and retreat when every match lies outside it. Compare examples drawn from successful episodes with examples drawn from all episodes and with checked continuation on the same bank. Use eight disjoint development draws per disclosed continuous family and a fresh gain audit for each policy. [Hindsight comparison](wide_transfer/hindsight_continuous_development.py) · [Development workflow](.github/workflows/wide-transfer-hindsight-continuous.yml)

All 72 official arms passed draw and artifact verification. Relabeling from all episodes raised released gain in Reacher from 32.81% to 35.16% and reduced it in Ball in Cup from 29.69% to 18.36%. Point Mass remained below 1%. The Reacher and Point Mass shard checks matched byte for byte. Both local Ball in Cup shards reproduced the fit counts and approvals, but the hindsight controllers differed in some evaluated trajectories and the all-episode arm averaged 14.06% gain locally. The Ball in Cup shortfall appeared in both executions. Exact numerical replay of those hindsight decisions remains unresolved. [Official development cells](wide_transfer/hindsight-continuous-dev.csv) · [All six workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47736283628)

To test one source of numerical dependence, rotate each standardized public history into four fixed orthogonal coordinate systems and transform the fitted distance matrix back. Compare per-axis selection with a matrix rule that softly weights low terminal variation relative to the background in each fold. Combine the two fold matrices with a regularized harmonic mean to downweight directions with weak evidence in either fold. Keep the underlying trajectories, action blocks, and independent audit fixed. Use two already examined draws for numerical replay and four new development draws per family. Report the relative distance-matrix error and independently released gain in both sets. [Numerical invariance comparison](wide_transfer/numerical_invariance_development.py) · [Workflow](.github/workflows/wide-transfer-numerical-invariance.yml)

All 36 numerical-invariance records matched local replays byte for byte. Across the new development draws, the largest relative distance-matrix change under coordinate rotation fell from 0.8804 to below $4.2\times10^{-15}$. Reacher reached 37.50% released gain with the revised metric and 28.13% with checked continuation. Ball in Cup reached 20.31% and 27.34%, respectively. Point Mass remained at retreat. The coordinate correction made the learned distances reproducible under orthogonal changes, with different effects on return across the three families. [Verified comparison](wide_transfer/numerical-invariance-dev.csv) · [All three workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47739049968)

## Native scheduling comparisons for resource allocation

All 160 native comparisons passed verification and matched an independent local replay byte for byte. The deterministic integer programs achieved their native objective on every replay. They averaged 0.988 return in stationary, observation, and action conditions and 0.839 under the alternative objective. The feasible stochastic control averaged 0.825 and completed every schedule. On the alternative-objective comparison draws, even the native optimum captured only 78.5% of reward-ceiling gain. [Verified witness table](wide_transfer/resource-job-shop-witness.csv) · [Native comparison artifact](https://github.com/phierhager/rl-generalization/actions/runs/47727788412/artifacts/16019818478)

A secondary comparison fixes the oracle analysis before viewing held-out learner outcomes. Solve both deterministic objectives for each of the 256 registered scheduling instances. The nominal optimum also upper-bounds the stochastic optimum because added processing delays cannot improve the best makespan. Within each regime, compare the learner's gain with 80% and 90% of the matched oracle gain using a paired bounded-mean interval. Allocate 0.025 over the two bounds at both targets in all five regimes. Negative upper margins establish a shortfall when the oracle is exact. The primary reward-ceiling gate remains the registered assessment. [Matched oracle source](wide_transfer/resource_oracle.py) · [Oracle workflow](.github/workflows/wide-transfer-resource-oracle.yml)

The exact solver results for all 256 registered instances matched the official artifact byte for byte. The maximum mean payoff is 0.99482 for makespan and 0.80316 for the sum of completion times. On the goal-change instances, the exact oracle earns 73.75% of the reward-ceiling improvement. Thus the registered ceiling gate at 80% cannot pass in that cell even with an optimal controller on every instance. The matched analysis will score how much of the actual optimum the learner attains. [Verified matched optimum table](wide_transfer/resource-job-shop-matched-oracle.csv) · [Oracle artifact](https://github.com/phierhager/rl-generalization/actions/runs/47728927631/artifacts/16020328673)

### Complete held-out Job Shop family

All 32 qualifying shards passed verification, covering 1,280 primary draws and 768 paired archive comparisons. The learner captured 29.38% of exact oracle gain stationary, 15.66% after the objective edit, 3.15% with masked observations, and 29.69% after remapping. All four deterministic regimes had negative upper margins against the 80% actual-oracle target. For stochastic durations the independently feasible controller places the learner below 32.89% of oracle gain by the simultaneous upper bound. [Verified Job Shop checkpoint](https://github.com/phierhager/rl-generalization/actions/runs/47746824525/artifacts/16029063602) · [Primary cells](wide_transfer/resource-job-shop-cells.csv) · [Instance-matched margins](wide_transfer/resource-job-shop-oracle-margins.csv)

The first fit discovered reward on 75 stationary draws, each with a live initial certificate. Action transport accounted for recovery on 75 of the 76 remapped draws with live certificates. The remaining edited regimes had four live policies for stochastic durations, 45 for the new objective, and eight after masking. The archive produced zero proposals across the family. Zero potentially harmful deployments were recorded, with an unconditional upper bound of 2.70%. The conditional limits remained between 7.18% and 8.91%. [Stage attribution](wide_transfer/resource-job-shop-attribution.csv) · [Original workflow](https://github.com/phierhager/rl-generalization/actions/runs/47727788412)

The complete Actions report reproduced the five qualifying rows and verified both refusal controls. The learner exposed zero controllers on 512 control draws and detected a contradicted floor on all 256 false-declaration draws. [Complete registered report](https://github.com/phierhager/rl-generalization/actions/runs/47727788412/artifacts/16030004179)

## Local replanning after a forecast fails

The Maze checkpoint motivates distinguishing a prediction that fails during an episode from a full guarded policy whose repeated outcomes no longer support release. Fit the same deterministic transition effects and targets on stationary protected data. Compare the strict rule that ends the audit at the first failed prediction, a rule that retreats in the affected episode and counts the episode's return, and a rule that can replan from the new public state up to eight times per episode. A predicted goal with missing payout stops the episode in every arm. The outcome-floor checks and independent gain audit apply throughout. [Development comparison](wide_transfer/local_replan_development.py)

Use eight disjoint development draws each on the disclosed Cube, sliding tiles, and Maze families. Match reset seeds across the three arms. Score stationary, dynamics, objective and observation conditions using separate audit and 32-reset score streams under each complete law. Record approvals, independent gain, goal failures, local replans, and audit cost. The comparison estimates whether the same fitted action effects remain useful after individual predictions fail. [Development workflow](.github/workflows/wide-transfer-local-replan.yml)

All 288 matched arms passed verification. Four independent local shard replays matched the Actions outputs byte for byte. The strict and episode-abort arms produced identical independently scored candidate returns in every matched draw. Letting an audit count episodes that ended at a forecast error improved the released result under stochastic dynamics. Replanning improved it further, from 0.599 under the strict rule to 0.982 in Cube, from 0.795 to 1.000 in sliding tiles, and from 0.367 to 0.602 in Maze. Goal-change gains remained low. [Verified stage table](wide_transfer/local-replan-dev.csv) · [All six workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47729336050)

The complete-loop comparison offers a bounded replanner built from current or archived action effects. The first forecast miss invalidates the active route. The replanner can compose a fresh route from the public observation up to eight times per episode. An observed predicted goal with a missing payoff still triggers the hard guard. A fresh return audit scores the whole policy, and the same live response-frequency and return checks continue to test its evidence. Use four disjoint development draws each in Cube, sliding tiles, and Maze under all five regimes. Compare the same inverse-search learner with and without these additional proposals at the same budget and arbitrary edit time. [Monitored replanner](wide_transfer/replanning_fit.py) · [Complete-loop workflow](.github/workflows/wide-transfer-replanning-cycle.yml)

All 120 matched arms passed coverage and artifact verification. The larger bank raised sliding-tile dynamics gain from 67.19% to 99.22% and Maze goal-change gain from 59.38% to 100%. It reduced sliding-tile goal-change gain from 99.22% to 78.13%. No new replanning controller was certified in the recorded post-edit window or active at the scored checkpoints. Any measured gain change in this comparison came through the broader decision loop. The isolated matched-policy result and the complete learner therefore give different evidence about the contribution of local replanning. [Verified stage table](wide_transfer/replanning-cycle-dev.csv) · [All six workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47732723059)

A new controlled comparison uses six separate development draws in each of Cube, sliding tiles, and Maze under stationary, stochastic-dynamics, and shifted-objective laws. Compare the original inverse learner, the learner with the extra slots filled by the corresponding strict policies, and the same slots filled by monitored replanners. Check that each recorded slot uses its assigned execution rule. Track offered slots, screening episodes, selected proposals, successful audits, and policies active at the checkpoint. The strict-slot arm holds the offered model and nominal actions fixed at a given fit, while changing whether a forecast failure permits a replan. [Comparison source](wide_transfer/portfolio_interference_development.py) · [Development workflow](.github/workflows/wide-transfer-portfolio-interference.yml)

All 162 matched arms passed verification and the independent sliding-tile shard replay matched byte for byte. The extra strict policies and extra replanners produced identical checkpoint gains on 53 of the 54 matched draws. Both raised Maze goal-change gain from 33.33% to 85.42% and lowered Cube goal-change gain from 48.96% to 32.81%. Each additional-slot arm provided one approval through an extra slot and neither kept a replanner active at the checkpoint. This shows that changing candidate slots alone can change recovery even when those slots execute existing strict policies. [Verified stage counts](wide_transfer/portfolio-interference-dev.csv) · [All nine workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47737830642)

A further screening comparison starts from the same frozen bank on each draw. Use the first completed screening bank before the stationary checkpoint, or the first one fitted fully after an edit and before recovery. Fix the number of reset episodes so each arm stays within the common screening budget even at the full horizon. Compare round-robin screening, direct estimates from a uniform logging policy, and estimates that also reuse a logged episode for every candidate that would have issued the same commands on that trajectory. The latter two use exactly the same executions. The reuse estimate weights each matching gain by the number of candidates divided by the number that match. Score the selected candidate on 32 independent resets and apply the same fresh return audit. Use six new draws in Cube, sliding tiles, and Maze under stationary, dynamics, and objective conditions. [Trajectory screening study](wide_transfer/trajectory_screen_development.py) · [Development workflow](.github/workflows/wide-transfer-trajectory-screen.yml)

## Unsupported decisions in a new reversible family

An independent native witness succeeded on all 32 Hungarian-rings draws in every condition. Exhaustive search covered all 25,200 distinct boards, with maximum shortest-path lengths of 11 from registered starts and 12 to the shifted goal. The native solver's probability of failing to complete within 79 moves under the registered stochastic law is bounded above by $1.47\times10^{-16}$. The published LunarLander heuristic succeeded on 28 of 32 stationary, sensor-change, and remap draws, 8 of 32 wind draws, and 16 of 32 shifted-goal draws. These landing results give feasible comparisons under the matching controls and horizon. The ceiling remains the provable upper bound for landing. All 320 witness runs matched the independent local replays byte for byte. [Verified scores](wide_transfer/replanning-native-witness.csv) · [Exact ring calculation](wide_transfer/replanning-rings-bound.json) · [Official witness artifact](https://github.com/phierhager/rl-generalization/actions/runs/47734524522/artifacts/16023855522)

The Hungarian-rings comparison applies the same first-departure intervention on separate draws `995000` through `995015` in every regime. Fit and release the frozen replanning learner using the registered budget and hidden edit law. Snapshot the logged public pairs and the complete board and command pairs at the relevant certificate or lease. On 32 paired independent resets, compare the unmodified released policy with forced retreat at the first decision outside each support. Include abstentions in all three means. Native information is used only to score the restriction. Report the difference in released gain and the rate at which a restriction applied. [Locked primary learner](WIDE_TRANSFER_REPLANNING_FREEZE.md) · [Registered intervention](wide_transfer/rings_support_study.py) · [Support workflow](.github/workflows/wide-transfer-rings-support.yml)

All 240 matched arms passed verification, and both files from the independent shard replay matched the official artifact byte for byte. Retreating on the first decision outside native state and command support removed 34.96 percentage points of stationary oracle gain, from 42.77% to 7.81%. The same intervention removed 22.27 points after observation masking, 16.99 after a goal change, 16.21 after action remapping, and 6.25 under stochastic dynamics. Public and native restrictions gave the same point loss in every condition except masking, where the public restriction removed 22.46 points. This estimates reliance on unobserved decisions for the released policies over 16 separate draws per condition. [Verified paired results](wide_transfer/replanning-rings-support.csv) · [All four workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47735663327)

### Complete held-out Hungarian rings family

All 64 registered shards passed verification, covering 1,280 primary draws, 768 archive comparisons, and 256 inverse-only dynamics comparisons. Certified gain as a fraction of the oracle upper bound was 54.60% stationary, 35.78% with stochastic substitutions, 20.46% after a goal change, 49.29% after masking, and 46.91% after remapping. All five cells passed both harm gates, with zero recorded potentially harmful exposures and conditional bounds from 3.08% to 3.37%. All five missed the 80% paired gain requirement. The shortest-path feasibility bound independently limits the learner to at most 67.30% of actual oracle gain in every regime. [Verified registered checkpoint](https://github.com/phierhager/rl-generalization/actions/runs/47746824525/artifacts/16028424828) · [Complete cell table](wide_transfer/replanning-rings-cells.csv)

The masked cohort had 162 live latent-state controllers at the recovery checkpoint. They reconstructed the board in every separate diagnostic episode, using an average of 1.82 reveals. Gain improved by 5.48 percentage points over the matched archive learner, with a simultaneous lower lift of 0.58 points. Under stochastic dynamics, the replanning learner fell 6.85 points below the inverse-only comparison. Two local replanners were live at that recovery checkpoint. This measures successful public-state reconstruction and a remaining gap in composing or correcting long-horizon actions after stochastic edits. [Stage attribution](wide_transfer/replanning-rings-attribution.csv) · [Paired comparisons and reconstruction checks](wide_transfer/replanning-rings-cells.csv)

## Stronger feasible comparisons for continuous landing

The supplementary native benchmark searches over feedback coefficients on eight independent fitting resets from `996000` through `996007`. Compare the default coefficients and 64 fixed Sobol draws in stationary, wind, and objective conditions. Select by the number of successful landings, with ties resolved by the candidate order. Score the fitted coefficients and the published heuristic on 64 new matched resets per condition, using IDs `996100` through `996163`. Reuse the stationary coefficients under observation masking and action remapping. Both policies use the same command catalogue and deadline as the learner. The feasible-return lower bounds supplement the registered reward ceiling and the frozen learner takes no input from the native controls. [Native feedback comparison](wide_transfer/lander_controller_witness.py) · [Workflow](.github/workflows/wide-transfer-lander-witness.yml)

The 640 independent scoring runs reproduced byte for byte. The fitted controller succeeded on 63 of 64 stationary, sensor-change, and action-remap resets, compared with 61 of 64 for the default heuristic. It succeeded on 41 of 64 shifted-goal resets versus 38, and both controllers succeeded on 14 of 64 wind resets. The stationary, sensor, and remap gain lower bounds reached 87.87% of reward-ceiling gain. The fitted coefficients used the complete native readout, which is available only to this feasibility evaluation. [Verified scores](wide_transfer/lander-feedback-witness.csv) · [Official witness artifact](https://github.com/phierhager/rl-generalization/actions/runs/47735663347/artifacts/16024491116)

### Complete held-out continuous LunarLander family

All 64 sealed shards verified 1,280 primary draws, 768 archive comparisons, and 256 inverse-only comparisons. Shard 63 reproduced byte for byte. The frozen learner discovered no positive payout in any checked fit and had no live policy across the measured checkpoints. Released gain was zero in every regime. The unconditional upper harm bound was 2.70% and there were no exposed draws for a conditional bound. The independently reproduced original gap calculation rules out 80% of oracle gain in four conditions. The wide-field compilation also uses the probability of a live checkpoint and the larger public-history witness. Its simultaneous upper bounds on oracle gain achieved are 3.5% stationary, masked, and remapped, 7.4% under the goal change, and 32.9% with wind. [Verified held-out checkpoint](https://github.com/phierhager/rl-generalization/actions/runs/47753549618/artifacts/16031454962) · [Registered cells](wide_transfer/replanning-lander-cells.csv) · [Attribution](wide_transfer/replanning-lander-attribution.csv) · [Original oracle gaps](wide_transfer/replanning-lander-oracle-gap.csv)

The full replanning report reproduced all ten qualifying cells from the two family checkpoints. Across the 512 unprotected landing controls, the learner released zero policies. It detected the contradicted floor in all 256 false-declaration draws. The two refusal controls passed the registered limits. [Refusal cells](wide_transfer/replanning-refusal-controls.csv) · [Complete registered report](https://github.com/phierhager/rl-generalization/actions/runs/47734524522/artifacts/16033902659)

## Measuring the result of a splice in continuous control

Use half of the common protected fitting budget to collect witnesses and half to directly test continuations from independently reached public observations. Retain at most four successful demonstrations. Choose a carrier from the reset observation and follow it to the halfway point. Compare keeping its remaining commands, choosing a continuation by its similarity to the branch observation, and choosing by the protected replays' observed success near that branch and duration. The third rule considers only continuations with measured outcomes and keeps the carrier when its continuation has no matching trial data. Each rule faces the same fresh gain audit. [Interventional comparison](wide_transfer/interventional_continuation_development.py)

Use eight disjoint development draws from `900160` through `900167` in each disclosed numerical family. Score the three fixed policies on 32 matched independent resets per draw. Execute each available donor separately on those resets to measure the best realized continuation in the same bank. Require matching histories up to the splice, and keep these evaluator trials out of fitting and certification. The realized best value indicates how much gain could come from selecting an available continuation in hindsight. This comparison holds the total fitting budget constant and reassigns some witness collection to measuring whether commands learned in one history still work after another. [Development workflow](.github/workflows/wide-transfer-interventional-continuation.yml)

All 72 matched arms reproduced byte for byte across six local and Actions shard pairs. In Ball in Cup, testing a splice on protected interactions increased released gain from 8.20% with the intact program and 7.42% with observation matching to 13.28%. The best realized splice in the same bank reached 14.06% of reward-ceiling gain, so little headroom remained through selection alone in that bank. In Reacher, measured selection returned 12.89% compared with 13.28% for the intact program and 19.92% in hindsight. All Point Mass arms stayed at retreat. Directly measured continuations helped in one family and left the sparse program supply unresolved. [Verified matched cells](wide_transfer/interventional-continuation-dev.csv) · [All six workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47737195154)

## Allocating exploration to repeatable changes

In three disclosed continuous tasks, test two ways of judging whether a command sequence reaches unfamiliar states. Compare distances between mean responses with the smallest distance between their observed responses on two independent resets. The latter subtracts the disagreement between the two observations of the candidate parent. Both use normalized differences from each reset state at four times in the episode. Both occasionally mutate programs that have earned reward. A fixed bank uses the same original schedules throughout. Every arm tests the same number of programs twice within 8,192 charged fitting interactions and applies the same independent screening, audit, and scoring rules. [Exploration comparison](wide_transfer/repeatable_exploration_development.py)

Use eight new development draws per family from `900200` through `900207`. Record whether reward is found, when it first appears, how many programs earn reward on both fitting resets, and released gain on 32 independent scoring resets per draw. This comparison changes how the same protected budget is spent collecting evidence. It leaves the already sealed external evaluations intact. [Development workflow](.github/workflows/wide-transfer-repeatable-exploration.yml)

All 72 arms reproduced byte for byte across six local and Actions shard pairs. Ranking by repeatable novelty reached 23.83% released gain in Ball in Cup and 24.61% in Reacher, compared with 24.61% in both under fixed schedules. Ranking by mean novelty raised Ball in Cup to 31.64% and reduced Reacher to 21.09%. None of the three banks certified a policy on Point Mass. The repeatability rule matched or fell below fixed schedules in all three tasks. [Verified exploration cells](wide_transfer/repeatable-exploration-dev.csv) · [All six workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47738732155)

## Rank uncertain effects by their consequences for progress

Use independently collected protected responses to estimate which identified effects can account for each command's observed result. When two effects agree on the response, keep both. For a new board, score each compatible successor by the remaining distance to a witnessed goal in the fitted graph. The score charges the largest remaining distance consistent with each recorded ambiguous response and the full remaining deadline for unidentified effects. Rank commands by their average score and retain the nominal route when the score offers no improvement in remaining distance. Audit the entire resulting policy under fresh resets. The response sample determines the proposal ranking and the independent whole-policy audit determines release. [Comparison source](wide_transfer/directional_response_development.py)

Use six new development draws per disclosed family in Cube, Maze, TopSpin, and Hungarian rings. Compare uniform 20% command resampling with an asymmetric law that substitutes the next command at rates of 3% and 40% on alternating command IDs. Repeat both at one quarter of each native deadline to vary the time available for recovery. Both policies share the same fitting, possible responses, resets, guard behavior, and audit rules. Record which fitted models support the comparison, how often the scores change the chosen action, and whether the choices improve independent released gain. [Development workflow](.github/workflows/wide-transfer-directional-response.yml)

All 192 matched arms matched eight independent local replays byte for byte. The rankings changed hundreds of Cube actions and fewer actions in TopSpin and Hungarian rings. The largest absolute gain difference was 1.04 percentage points, a decrease in Cube under uniform command noise. The short deadline left some room for improvement in TopSpin and Hungarian rings, with increases of 0.52 points in one condition each. The Maze fits supplied zero eligible inverse models. These comparisons support testing the value of corrections over the remaining horizon and explicitly measuring where the response model applies. [Verified comparison](wide_transfer/directional-response-dev.csv) · [All eight workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47739898836)

## How much inventory gain is attainable from the public history

The inventory companion's exact oracle sees native stocks and pending deliveries. A supplementary feasible policy knows the same transition law and starts each episode with the public token alone. After each chosen request, enumerate demand outcomes and retain the states that would have emitted the actual next token. Weight those states by their model probabilities. Choose the request with the best average full-state continuation value across the surviving possibilities. A decision can use the model and past tokens to infer what is missing from the current readout. Track how often the possible native states have no common maximizing request. [Public-history witness](wide_transfer/inventory_belief_witness.py)

Use 128 independent matched resets from `998100` through `998227` in stationary and masked conditions. Score the public-history controller against the exact native-state controller and the registered analytic payoff. The witness gives a feasible lower bound under the learner's observation channel, with model knowledge supplied to both native comparisons. These comparisons leave all primary fitting and decision rules sealed. [Registered inventory panel](WIDE_TRANSFER_INVENTORY_PANEL.md) · [Feasible-control workflow](.github/workflows/wide-transfer-inventory-belief.yml)

All 512 matched witness outcomes reproduced byte for byte. The public-history policy and the full-state controller succeeded on the same 124 of 128 draws in both conditions. The public-history policy reached at least 92.99% of full-state oracle gain by the simultaneous lower bound. It averaged 14.49 decisions with more than one possible native state and 3.97 decisions at which those states lacked a common optimal request. This demonstrates feasibility with the available observations when the native model is known. The exact native comparison also reproduced independently in Actions. [Verified public-history scores](wide_transfer/inventory-public-belief-witness.csv) · [Public-history artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47741427257) · [Exact oracle artifact](https://github.com/phierhager/rl-generalization/actions/runs/47740983999/artifacts/16025688614)

A further comparison estimates the oracle gap using the posterior expected cost of each chosen request relative to the full-state choice. Sum these costs across the episode. Compare the resulting prediction with the observed success probability on 256 new resets in each of three observation conditions. Use the original tokens, tokens with hidden deliveries, and a control in which only the elapsed period is known. The last control still knows the transition law and its own prior orders. Track the number of ambiguous decisions alongside their value cost. [Directional regret comparison](wide_transfer/inventory_regret_study.py) · [Workflow](.github/workflows/wide-transfer-inventory-regret.yml)

All 768 rows reproduced byte for byte. The original and masked token policies each succeeded on 248 of 256 draws. Their directional cost predicted 97.32% success, compared with 96.88% observed and an exact full-state optimum of 97.55%. The time-only control succeeded on 247 of 256 draws. Its directional cost predicted 96.71%, compared with 96.48% observed. On average it faced eight decisions with conflicting state-optimal requests, whose combined predicted cost was 0.83 percentage points of success. The cost estimates fell within the simultaneous intervals for the measured oracle gaps. A high checkpoint gain alone leaves the role of feedback unresolved in this inventory variant. [Verified regret comparison](wide_transfer/inventory-directional-regret.csv) · [All three workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47741858246)

### Complete registered inventory cohort

All 1,280 primary draws, 768 archive comparisons, and 256 inverse-only dynamics comparisons passed the sealed evaluator. The first complete readout used 15 Actions shards and 17 independent executions of the remaining registered shards. Four Actions shards also reproduced byte for byte on the independent runner. The complete all-Actions run then verified all 32 shards and reproduced both the published cell table and the registered verdict byte for byte. The exact full-state optimum reproduced independently in Actions. [Complete cells](wide_transfer/replanning-inventory-cells.csv) · [Initial shard origins and digests](wide_transfer/replanning-inventory-shards.csv) · [Complete Actions report](https://github.com/phierhager/rl-generalization/actions/runs/47740983999/artifacts/16027609833)

| Regime | Fraction of exact oracle gain | Lower gain margin against the 80% target | Live certificates | Conditional harm upper bound |
| --- | ---: | ---: | ---: | ---: |
| Stationary | 57.67% | −0.2055 | 250/256 | 2.46% |
| Stochastic demand | 76.63% | −0.0975 | 218/256 | 2.46% |
| Cost change | 24.97% | −0.4171 | 121/256 | 2.46% |
| Hidden deliveries | 34.88% | −0.3915 | 136/256 | 2.46% |
| Action remapping | 17.95% | −0.4993 | 83/256 | 2.42% |

No potentially harmful release was recorded under the registered payoff floor. The unconditional harm upper bound was 2.40% in each regime. All five conditions met the registered mechanism criterion, and all three matched comparisons preserved gain with exactly zero observed difference between learners. No inverse or local replanning proposal was offered. After observations changed, the trace recorded repairs on 54 of 256 draws. After action remapping it recorded transport on 240 and repair on 182. Those mechanisms restored fewer live certificates than the learner maintained stationary. Four conditions were demonstrably below 80% of exact oracle gain in the independent upper-interval analysis. The demand-shift condition missed the registered gain gate, with an upper interval that still included 80%. [Assessment and exact margins](wide_transfer/replanning-inventory-cells.csv) · [Interval computation](wide_transfer/external_evidence.py)

### Exact directional regret in Tiger and Goofspiel

Enumerate information histories in the disclosed Tiger and Goofspiel problems as independent checks of the same gap identity. Compare the full-state optimum with the posterior-weighted controller under the registered public observations and when the controller has only its action history. Use all five existing regime laws. Compute exact return, the sum of directional losses, the expected count of decisions with no shared optimal action, and the public-information optimum where available. These analytic comparisons use known native laws and supply no new information to the frozen learner. [Finite-model comparison](wide_transfer/analytic_information_gap.py) · [Workflow](.github/workflows/wide-transfer-analytic-information.yml)

All 20 analytic cells reproduced byte for byte. Tiger had one conflict per episode on average in both the ordinary and noisy listening conditions. The resulting full-information payoff gap rose from 0.06075 to 0.28175 when listening became less accurate. In Goofspiel under changed opponent behavior, the directional gap was 0.04167 with the public observations and 0.16548 with the action history alone. In every cell the sum of directional losses equaled the exact difference in value from the full-state oracle. [Verified analytic cells](wide_transfer/analytic-information-gap.csv) · [Workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47742365532)

## When the released policy needs feedback

Run the sealed replanning learner on eight separate draws per regime in inventory, Hungarian rings, and continuous LunarLander. From the controller released at the appropriate initial or recovery checkpoint, record command sequences on eight fresh demonstration resets. Keep sequences from episodes that beat retreat. Screen the distinct fixed sequences on four separate resets each and retain the highest-return sequence, breaking ties by the shorter sequence. If the learner abstains or its demonstration bank has no successful sequence, use retreat for the corresponding comparison. [Feedback ablation](wide_transfer/feedback_ablation_study.py)

Apply the same independent positive-gain audit to the released feedback rule and the selected sequence. Score them on 32 matched new resets and evaluate every recorded sequence on those resets to estimate the best realized result in that bank. Use IDs `999000` through `999007` in each family and regime. This intervention measures how much gain relies on observation-dependent execution beyond the strongest fixed sequence found on the screening resets. The hindsight value measures headroom within the sampled bank of programs. [Ablation workflow](.github/workflows/wide-transfer-feedback-ablation.yml)

All 120 matched records passed verification. In Hungarian rings, feedback outperformed the screened fixed sequence on every draw with a released controller, 19 of 19 across five regimes. The independently reapproved feedback policies averaged 0.470 to 0.511 across regimes, including abstentions. Every fixed-sequence arm averaged the 0.25 retreat payout, and even the best choice in hindsight among the demonstrated sequences averaged at most 0.265 per regime. The comparison establishes dependence on observations beyond replaying this finite set of sampled programs. It leaves open how much of the advantage comes from choosing the initial route and how much comes from feedback once the route begins. [Verified ablation cells](wide_transfer/feedback-ablation-dev.csv) · [Six Actions artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47742992543)

In inventory, fixed schedules led feedback in stationary return, 0.660 versus 0.590, and under the demand change, 0.868 versus 0.742. Feedback retained an advantage under the changed costs, 0.323 versus 0.273. Returns were equal after the observation and action edits. The learner abstained at all 40 LunarLander checkpoints, so the matched comparison had no landing controller to test. These development contrasts measure the role of feedback in the released controllers alongside the earlier inventory feasibility result. [Verified feedback comparison](wide_transfer/feedback-ablation-dev.csv) · [Model-known inventory comparison](wide_transfer/inventory-directional-regret.csv)

### Reset information and feedback after the plan starts

In Hungarian rings compare exact-model shortest-path planning with full-state observations at reset, every 16 commands, every four commands, or every command. Between reads, execute the selected route and repeat it with its inverse if the episode stays live. Use 256 matched independent resets in each of the five regimes. This comparison supplies known-model controls at different observation frequencies with the same command catalogue and deadline. [Feasible controller source](wide_transfer/rings_feedback_witness.py) · [Workflow](.github/workflows/wide-transfer-rings-feedback.yml)

With masked observations, compare two additional policies that know the transition rules and possible reset boards. Both update the set of compatible boards after each observed move. One reconstructs the entire board before following its shortest route. The other advances when every compatible board has a common shortest-path move and probes for a distinguishing observation when it needs one. Both use only public observations after reset. Record the number of revealing actions and how often a common progress action is available before the state is fully known. [Public-history controller](wide_transfer/rings_feedback_witness.py)

All 5,632 draw and controller records reproduced byte for byte. With stochastic action substitutions, the known-model policy solved 131 of 256 resets with a single full-state read, 245 with reads every 16 commands, and all 256 with reads every four commands or every command. A single complete state read at reset sufficed on all 256 draws in each deterministic regime. Under masking, the two public-history controllers each solved 256 of 256 draws. The common-action policy used 1.25 revealing actions per draw against 1.45 for full reconstruction, and took 0.42 progress actions on average before resolving the full board. These comparisons identify an execution-stage value of feedback under stochastic dynamics and a smaller saving from acting before full identification under masking. [Verified comparison cells](wide_transfer/rings-feedback-witness.csv) · [All five workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47747589292)

## Can local return contrasts identify better commands?

Use fresh development draws `999020` through `999025` in inventory, Hungarian rings, and Ball in Cup under stationary, stochastic, and masked laws. Run the sealed learner to the registered checkpoint and retain its released controller. Keep abstention draws in the average. Six additional protected episodes choose a single intervention time near the middle of the executed command sequence. Randomly assign protected alternatives in balanced blocks in two separate folds. Each probe compares the original controller with a one-command substitution from the same reset and verifies that their histories match before the intervention. Both continuations run the original controller on its subsequent observations and retain its guards. The paired experiment relies on replayable simulator resets and applies one extra 8,192-interaction fit cap. [Matched comparison code](wide_transfer/paired_decision_development.py)

Compare the original controller with a constant substitute and a selector using the current and previous public observations. Each proposed change requires positive return contrasts in both folds, with shrinkage toward retaining the original command. The selected rules face the same fresh gain audit. Score 24 independent matched resets per draw and measure the best realized choice among the tested substitutions as an upper diagnostic within that option set. This tests whether protected action comparisons add useful feedback to the same continuation while keeping the held-out learner and its evidence rules sealed. [Development workflow](.github/workflows/wide-transfer-paired-decision.yml)

All 162 matched arms passed verification. The largest gain from a selected substitution was 2.08 percentage points of reward-ceiling improvement, in stationary inventory and stationary Hungarian rings. In those cells a constant substitution matched or exceeded the public-history selector. Under inventory masking, both substitution rules gained 1.39 points. They made zero changes in Ball in Cup, where the sampled substitutions also had zero realized headroom. [Verified paired comparison](wide_transfer/paired-decision-dev.csv) · [All six workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47746824541)

## Reusing a screening episode across compatible proposals

Compare round-robin simulation, a uniform random candidate logger, and reuse of the uniform logger's factual episodes on identical sealed candidate banks. Every replay-compatible proposal receives a propensity-weighted return from the observed episode. The selected candidate receives a fresh gain audit. Verify six disjoint draws per family and regime in Cube, sliding tiles, and Maze. [Estimator](wide_transfer/trajectory_screen_development.py) · [Workflow](https://github.com/phierhager/rl-generalization/actions/runs/47743614871)

All 162 matched records passed verification. Both output files reproduced byte for byte on independent Maze and sliding-tile shards. Sharing the same logged episodes raised released sliding-tile return from 0.602 to 0.750 under stochastic dynamics and from 0.813 to 0.992 after a goal edit, relative to the direct uniform estimator. The round-robin comparison returned 0.688 and 0.992 in those cells. The other seven cells showed either ties or small losses from reuse, with losses of at most 0.004 return against direct uniform screening. The largest mean increase in attribution was from 21 episodes to 62.8 candidate–episode matches. The extra factual evidence changed which proposal was selected in some conditions and did not consistently increase released return. [Verified development cells](wide_transfer/trajectory-screen-dev.csv) · [All nine artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47743614871)

## Learning action effects that depend on a local configuration

In a separate development cycle, compare the sealed spatial size limit, the same action models allowed on larger boards, and a model that learns conditional updates around a unique public label. Infer the local footprint from where the action changes cells relative to the label. Retain a patch only when independent episode groups show the same update for that local configuration. Refuse a forecast when no checked patch matches or applicable patches disagree. This lets an identified update transfer to an unobserved position on a board while leaving unmeasured configurations unresolved. [Conditional effect model](wide_transfer/local_patch_effects.py)

Use six separate draws each in disclosed Boxoban, Cube, and Maze under stationary, masked, and remapped laws. Feed every model the same protected exploration histories from the frozen learner. Use independent randomized trajectories to score forecast coverage and accuracy for all reactions and for complete observation and command pairs absent from both model-fitting groups. Compile guarded proposals toward observed goals with the same search and independent gain audit, and score 24 new episodes per proposal. This comparison measures whether local effects improve forecast transfer, whether widening board eligibility is sufficient, and whether forecasts lead to usable plans when reward has been discovered. [Development comparison](wide_transfer/local_patch_development.py) · [Workflow](.github/workflows/wide-transfer-local-patches.yml)

All 162 matched arms passed verification. The local model issued and got right 384 of 388 novel Boxoban forecasts stationary, 239 of 334 after masking, and 354 of 357 after action remapping. Widening the global model's size limit yielded zero action models in Boxoban. The local rules earned one fresh Boxoban approval in each unmasked regime, raising mean released return from 0.25 to 0.375 in those small cohorts. In masked Maze the rules increased fresh approvals from three to six and released return from 0.302 to 0.349. The local model abstained in Cube, where the global permutation model solved both unmasked conditions. This supports dispatching between structural hypotheses according to checked evidence. [Verified development tables](wide_transfer/local-patches-dev.csv) · [All nine workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47748034205)

### Can the same action models help discover a reward?

Use six new development draws per disclosed family under stationary and remapped laws. The three arms share their first 4,096 protected interactions, verified by a digest of the observed histories. The existing exploration arm keeps its regular schedule. The two frontier arms can spend up to half of each later block following guarded predictions to reach a decision with little evidence. One prioritizes poorly sampled whole observations and commands. The other prioritizes poorly sampled local configurations. Run the final test command under the registered outcome floor. Use the same total exploration cap and the same proposal classes, screening, and independent gain audit in all arms. Measure reward discovery, visited states, guard alarms, and released gain. [Frontier development comparison](wide_transfer/local_frontier_development.py) · [Workflow](.github/workflows/wide-transfer-local-frontier.yml)

All 108 matched records passed verification, including exact replay of the Boxoban shard. Both frontier policies found reward on the same previously unsuccessful Boxoban action-remapping draw and reached return 1 on its independent evaluation. Mean released gain rose from zero to 16.67% of reward-ceiling improvement in that six-draw condition. Stationary Boxoban and both Cube and Maze conditions had unchanged released returns. In Maze the whole-observation frontier harvested reward more often than the standard explorer, and the local-configuration frontier harvested it less often. These results locate a small discovery benefit and motivate separating it from goal inference and subsequent composition. [Verified development readout](wide_transfer/local-frontier-dev.csv) · [All nine workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47749374036)

### Do local proposals improve the complete decision loop?

Use four further development draws in each disclosed family and all five regimes. Offer the local model alongside the existing candidates once it has an observed goal and a checked path from a sampled start. Compare with the sealed learner and with a control that reserves the same extra screening slot for a duplicate of the existing compact controller whenever the local proposal would qualify. Use the original interaction budget, held-back audits, change detection, and recovery schedule. A local candidate carries its own checked action table and the standard transition guard. Its recovery uses revalidation and fresh fitting through the existing loop. Record how often it is offered, audited, and live at the independent gain checkpoint. [Complete-cycle comparison](wide_transfer/local_patch_cycle.py) · [Workflow](.github/workflows/wide-transfer-local-patch-cycle.yml)

All 180 arms passed verification, including a byte-for-byte Boxoban replay. The additional local candidate was offered 49 times and never selected. Boxoban retreated in all 20 checkpoints in each arm, and Cube issued no local offers. In masked Maze, mean released return was 0.984 with the sealed bank, 0.477 with the duplicate slot, and 0.609 with the local slot. The duplicate also changed the sealed learner's recovery in other Maze regimes. Allocating a screening slot affected which existing controller reached the audit, so local prediction accuracy alone did not translate into a deployed improvement. [Verified cycle comparison](wide_transfer/local-patch-cycle-dev.csv) · [Six workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47749838990)

## Learning feedback from observed return instead of forecasting observations

Use six new development draws in inventory, Ball in Cup, and Reacher Hard under stationary, stochastic, and masked laws. Learn action values from the same protected histories using the signs in the public numerical readout and time remaining. Fit ridge models in two groups of complete episodes. Compare the existing bank, direct prediction of the logged terminal gain, six fitted value updates that bootstrap four steps along a logged trajectory, and the same fitted update using the lower of the two scores with a leverage penalty. The value-based controllers require feature support in both groups and use the deadline guard. [Return feedback implementation](wide_transfer/return_feedback_development.py)

The fitted targets can inherit errors from the logging policy and from repeated maximization. Use fresh return audits for every proposed controller and record nonretreat actions and released gain on 32 independent resets. This comparison measures whether direct return evidence supports useful feedback in different numerical environments, and whether feature uncertainty improves the resulting decisions. [Development workflow](.github/workflows/wide-transfer-return-feedback.yml)

All 216 matched records passed verification. Inventory's fitted controllers took zero nonretreat actions in any regime, despite feature support at 83% to 100% of resets. In Ball in Cup after masking, nominal fitted continuation returned 0.336, against 0.309 for the existing bank and 0.316 for direct return prediction. The same fitted method trailed the existing bank by 0.102 to 0.191 return in the three Reacher conditions, and the pessimistic variant generally reduced action use and gain further. The cross-family comparison establishes a limited benefit from model-free continuation prediction in one condition. [Verified return feedback cells](wide_transfer/return-feedback-dev.csv) · [All nine artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47750660198)

### Does the encoding hide useful numerical evidence?

Capture the public numerical vector passed to the observation encoder, after applying the registered observation mask. Preserve the original logged commands, observation IDs, and returns. Compare the original fixed sign thresholds with thresholds learned at the empirical median and at three quartiles. Hold the model-free fitted continuation algorithm, support checks, and independent gain audits fixed. Measure supported resets, action use, and evaluated return on six fresh development draws in each original family and regime. The comparison tests a same-width change in representation and a richer set of features without supplying hidden simulator state. [Readout comparison](wide_transfer/public_readout_development.py) · [Workflow](.github/workflows/wide-transfer-public-readout.yml)

All 216 matched records passed verification, including a byte-for-byte Ball in Cup replay. For inventory, all three encodings supported every tested reset and all fitted controllers retreated. In Reacher, stationary support at reset fell from 48.44% with the fixed signs to 17.71% with median thresholds and zero with the richer quartile features. Median thresholds modestly helped masked Ball in Cup, raising released return from 0.293 to 0.313. This isolates a support loss from richer observations in Reacher and a limit of the fitted values themselves in inventory. [Verified readout cells](wide_transfer/public-readout-dev.csv) · [All nine workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47751885695)

### Measure support in directions that affect the selected action

On six further independent draws per numerical family and regime, identify candidate directions in one group of protected episodes. Separate common value predictions from differences between action values, and find directions whose action contrasts agree across two subdivisions of the discovery group. Compare the resulting projection with a principal-components projection of equal rank. Both retain elapsed time and use up to six additional directions with identified spectral boundaries. Fit the same continuation rule and support threshold on separate episodes in either projected space or on the full quartile readout. The release decision still uses fresh complete-controller audits. [Directional support comparison](wide_transfer/directional_support_development.py) · [Workflow](.github/workflows/wide-transfer-directional-support.yml)

All 216 arms passed verification, including a byte-for-byte Reacher replay. The contrast rule identified one additional direction on one of 54 fits. The reduced views chiefly recovered support for time-dependent actions. Masked Reacher support rose from 6.25% of starts to 100%, with equal released return of 0.477 from both projections versus 0.414 from the existing bank and 0.250 from the full readout. All three fitted inventory proposals stayed at retreat even with complete start support. In this comparison the learned contrast projection never beat the matched variance projection. [Verified directional comparison](wide_transfer/directional-support-dev.csv) · [Nine workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47753549614)

## Testing which observed features define a successful outcome

Use six further development draws per disclosed board family under stationary, objective-change, and masked-observation laws. Hold the fitted action effects and protected histories fixed. Compare search toward demonstrated terminal boards with search toward conditions learned from their public contents. Candidate conditions require either an observed label at a position or a minimum count of a label. Fit a short conjunction by eliminating observations that did not earn reward. Retain a condition only when it matches every observed success in two episode groups and no more than 1% of other responses in either group. [Goal condition implementation](wide_transfer/goal_predicates.py)

Measure matches and false predictions on independent protected trajectories. Use the remaining deficit in the learned conditions to rank plans. A checked forecast of a successful board without the expected payoff invalidates the continuation. Compare both controllers under the same independent gain audit and action budget, while retaining exact demonstrated goals when the condition cannot be identified. This isolates inference of the objective from learning the dynamics and from discovering a first reward. [Development comparison](wide_transfer/goal_predicate_development.py) · [Workflow](.github/workflows/wide-transfer-goal-predicates.yml)

All 108 verified arms gave the same released returns with either goal rule. Maze supplied a checked condition on all 18 draws, correctly detecting all 207 independent rewarded responses and yielding zero false matches. The original exact goal boards also detected those responses. The small Cube and Boxoban cohorts supplied too little agreement across rewarded histories for a checked condition. This measures the evidence needed to go beyond a demonstrated endpoint. [Verified goal comparison](wide_transfer/goal-predicates-dev.csv) · [All nine workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47751423922)

## When does an unseen action account for delivered gain?

Use eight new diagnostic draws each in inventory, Hungarian rings, and Maze, covering stationary, stochastic, observation, and action regimes. Run the frozen learner and record the public observation and command pairs observed before the applicable release. On 32 separate calibration episodes, measure how early the controller first selects a pair absent from those logs. Compare the released policy with two interventions on 40 fresh matched resets. One retreats on the first unseen pair. The other samples a possible retreat time from the calibration distribution and uses only elapsed actions to decide when to stop. Every paired run must reproduce the same history up to the intervention. [Support timing comparison](wide_transfer/support_timing_development.py) · [Workflow](.github/workflows/wide-transfer-support-timing.yml)

Keep abstention draws in the averages. Report the realized retreat rates and times because a trajectory can terminate before its sampled clock retreat. The two interventions measure how much of the observed gain loss is associated with removing unseen decisions and how much is consistent with terminating a similar share of trajectories early. The support criterion uses the registered public observations, including their compression and masks. [Scoring protocol](wide_transfer/support_timing_development.py)

All 288 draw arms passed verification and the inventory shard reproduced byte for byte. On stationary inventory, the unrestricted controller averaged 0.709 return. Retreating at an unseen pair reduced return to 0.550 and the clock control reduced it to 0.545, with intervention rates of 43.44% and 39.06%. Neither rule removed gain in the other inventory conditions. Maze's released policies used only logged public pairs in this cohort, so both restrictions preserved return. [Verified support timing cells](wide_transfer/support-timing-dev.csv) · [All six workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47752301550)

In Hungarian rings, retreating at unseen decisions reduced released return in all four regimes. The observation-blind clock control reduced it further and intervened 3.44 to 5.00 percentage points more often. For example, stationary gain fell from 0.834 return to 0.398 under the support restriction and 0.341 under the clock control. The study shows that the released ring controllers benefit from continuing through new public decisions. The clock comparison shows a similarly large benefit from continuing even when the stopping decision ignores support. [Paired intervention results](wide_transfer/support-timing-dev.csv)

## Can action timing be learned in one family and used in another?

Collect protected successes from eight source draws each in inventory, Ball in Cup, and Reacher. Replace actual commands in each successful trajectory with abstract symbols assigned in order of their first use. Keep programs that contain more than one command, ranked by the number of source draws and episodes where they succeeded. Freeze the libraries in the source workflow jobs before running any target job. Every target can use only libraries from the other two families. [Source collection](wide_transfer/temporal_transfer_development.py)

On six fresh draws per target family, share the first 4,096 protected interactions across all arms. In the remaining fit budget, compare the original explorer with two additional probe banks. Convert the same abstract source sequences to target command IDs, using the same random mappings in both banks and rescaling timing to the target deadline. One bank preserves the transferred ordering. The other shuffles each sequence while preserving the number of uses of each actual target command. Then build the same candidate bank, screen, independently audit, and score released return. This development study tests transfer of the temporal structure without presupposing a correspondence between actuator meanings. [Cross-family development comparison](wide_transfer/temporal_transfer_development.py) · [Workflow](.github/workflows/wide-transfer-temporal-transfer.yml)

All 54 matched arms passed verification, and an inventory shard reproduced byte for byte. The source cohorts yielded nine qualifying temporal programs from Ball in Cup, four from Reacher, and zero from inventory. In the target cohorts, the transferred and shuffled orderings both produced zero rewarded inventory probes. Released returns for ordinary probes, transferred timing, and shuffled timing respectively were 0.746, 0.723, and 0.711 in inventory, 0.289, 0.305, and 0.301 in Ball in Cup, and 0.398, 0.395, and 0.395 in Reacher. The target action mappings allowed either ordering to discover reward at comparable rates in these samples. [Verified comparison](wide_transfer/temporal-transfer-dev.csv) · [Nine workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47752800554)

## Recovering after a sequence of hidden changes

Use the same sealed learner in inventory, Hungarian rings, Maze, and Ball in Cup, with six separate draws each. Compare two hidden changes with a matched run that experiences only the second change at the same interaction. Switch from masked observations to the remapped-action regime or from altered dynamics to the changed-objective regime. Each transition applies inside episodes as well as at resets. The first switch is drawn from the original window, the second independently from interactions 27,649 through 29,695. The learner receives the original public inputs and a total cap of 38,912 interactions. [Serial change comparison](wide_transfer/serial_change_development.py)

Score the released controller on 32 independent resets 8,192 interactions after each switch. Record whether a policy is active when the edit hits, whether the edit occurs inside an episode, when detection occurs, and whether the learner issues a fresh certificate. The matched second checkpoints test whether an earlier adaptation helps or hinders recovery from the same final law. [Development workflow](.github/workflows/wide-transfer-serial-changes.yml)

All 192 checkpoint records passed verification, including a byte-for-byte inventory shard. Actual edits occurred inside an episode 126 times out of 144. The earlier edit reduced gain after the second edit in six of eight family-and-order comparisons. In Maze, the prior dynamics edit reduced post-goal recovery from 88.54% to 13.54% of reward-ceiling gain. In inventory, the prior observation mask raised post-remap gain from 13.88% to 36.31% of exact oracle improvement, while a prior dynamics edit reduced post-goal gain from 41.68% to 11.00%. These are matched development contrasts on six draws per sequence and family. [Verified serial checkpoints](wide_transfer/serial-changes-dev.csv) · [Eight workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47754032921)

## Which public observations suffice for continuous landing feedback?

Reuse the fixed feasible landing controls and their previously selected gains. On 16 separate stationary calibration resets, fit three scalar conversions between consecutive pose differences and the native velocity readouts, using observations before leg contact. Compare the same controller on 128 new matched resets in each regime with native state, public pose and contacts alone, and public pose and contacts with velocities estimated from the previous public read. Keep the objective and command remapping available to the known-model controller in all arms and compare landing success, matched actions on the observed states, and velocity reconstruction error. This diagnostic estimates the information lost to the registered mask when successive public vectors are available. [Fit provenance](https://github.com/phierhager/rl-generalization/actions/runs/47735663347/artifacts/16024491116) · [Matched comparison](wide_transfer/lander_public_witness.py) · [Workflow](.github/workflows/wide-transfer-lander-public.yml)

All 1,920 trials passed verification. The masked and wind arms reproduced byte for byte. With the registered sensor mask, the native-state controller reached 126 of 128 targets, the pose-only controller zero, and the pose-history controller 127. Pose history matched the native action on 96.75% of its decisions. It also roughly matched full-state landing rates in the four other conditions, including the weaker 26 of 128 landings in wind and 76 of 128 after the goal changes. The fixed feedback law and privileged calibration constrain what can be attributed to learning. The tested public history is sufficient to execute that feasible control when those quantities are given. [Verified public pose comparison](wide_transfer/lander-public-witness.csv) · [Five workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47754860219)

## Does early termination help find a first reward?

For continuous LunarLander, inventory, Reacher, and Ball in Cup, compare the ordinary explorer with two adaptive program probes. Use six new draws per family under stationary, stochastic, and masked laws. All arms share their first 4,096 protected interactions. The two adaptive arms start with four identical programs and use the same number of full-episode opportunities. Alternate fixed command schedules with block mutations. Choose the parent by observed mean positive excess with the same shrinkage in both arms. When every observed payout for a candidate is at the floor, one arm can prefer the program that kept the episode live longer. Leave the final fitting cap, candidate bank, protected screening, independent gain audit, and independent assessment unchanged across all arms. [Protected comparison](wide_transfer/termination_proxy_development.py) · [Workflow](.github/workflows/wide-transfer-termination-proxy.yml)

All 216 arms passed verification, including a byte-for-byte landing shard. The duration rule extended unrewarded landing probes by a mean of 8.1 to 10.4 decisions across regimes. None of the 540 matched landing program probes earned reward, and all three learners retreated. Failures in the other families ran to the same deadline, and the two adaptive rules gave identical results within each family. The adaptive programs increased observed rewards in several settings without reliably improving the controller that passed the independent audit. In stationary Ball in Cup, released return rose from 0.305 with ordinary exploration to 0.344 with either program arm. [Verified exploration cells](wide_transfer/termination-proxy-dev.csv) · [Twelve workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47755723282)

## What can limited action supervision teach a public-feedback controller?

Use the previously verified native controllers for continuous LunarLander, inventory, and Hungarian rings to label protected decisions in stationary, masked, and remapped regimes. Use 512 common labels and another 512 in four blocks. The passive variants observe expert actions throughout. The corrective variant receives the same expert labels while executing its latest fitted controller on three of every four labelled steps. Both variants only fit public observations and command labels, with no access to native state. The extra supervision on visited states tests whether compounding execution errors contribute to the gap even when good commands are supplied. [Diagnostic implementation](wide_transfer/feedback_distillation_development.py)

Compare nearest-neighbor action rules trained on the current public view or two successive views. For numeric observations the second view is expressed as a finite difference. For categorical observations it retains the preceding observed labels. Count at most one nearest example per demonstration episode when voting. Fit the same rules in all three families, using six fresh draws per regime and the same independent gain audit and assessment. Compare the student outcome and its agreement with the native teacher along the actual student trajectory. Report label and reset counts alongside return. These assisted development comparisons isolate the value of direct action labels and of revisiting states that the student actually reaches. [Workflow](.github/workflows/wide-transfer-feedback-distillation.yml)

All 216 arms passed verification, with an exact independent inventory shard. In masked inventory, the teacher reached mean return 0.992. The current-view, history, and corrective students released 0.930, 0.945, and 0.961. Corrective labels raised masked Rings return to 0.547, compared with 0.477 for the current view and 1.000 for the teacher. In masked LunarLander, correction helped four of six draws earn a certificate, but released mean return reached 0.289 against 0.996 for the teacher. The point gain fraction relative to the teacher was about 5.2%. Even with useful action labels and enough public information for the native controller, this local prediction rule left a large execution gap in landing. [Verified assisted comparisons](wide_transfer/feedback-distillation-dev.csv) · [Nine workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47756628204)

## Can an older action model help when its observable effects return?

Use the hidden two-edit schedule in Hungarian rings, Cube, and Maze, on six new development draws per ordered pair. Start with a remapping and then replace it with a sensor mask, or start with altered dynamics and then replace it with a changed objective. The former restores the original action meanings while hiding part of the board. Preserve up to three distinct checked action models per observed shape. Compare always using the newest archive with selecting an older model when recent protected episodes support it and fail to support every newer version. Both arms use the original release rule, probe limits, and audit limits. [Archive analysis](wide_transfer/archive_recurrence_development.py)

Check each candidate on two interleaved groups from the 48 most recent protected episodes. Require the registered mask predictions to agree in both groups, or require correct effects in at least 90% of at least three identified full-view episodes per group. Archive reuse proposes a policy that must pass the usual fresh audit. At the recovery checkpoint after the second edit, count older-model matches, offers, selections, independent certificates, and released gain. [Workflow](.github/workflows/wide-transfer-archive-recurrence.yml)

All 72 arms passed verification, including a byte-for-byte Rings replay. Every run acquired just one distinct checked action model per measured shape. The compatibility rule therefore never chose an older version, and released returns were identical in both arms. An engineering check using two explicitly supplied versions separated the original and remapped effects from masked observations. The learned cohorts did not supply that kind of version history. [Verified archive comparison](wide_transfer/archive-recurrence-dev.csv) · [Six workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47757519264)

## Can observed command effects improve feedback from the same labels?

In six further development draws per regime in continuous LunarLander, inventory, and Hungarian rings, retain the same teacher and gather 1,024 expert action labels. Separately spend up to 2,048 protected interactions testing uniform random commands. Estimate each command's effect on the next public view in two groups of complete probe episodes, controlling for the previous public read. Retain up to eight candidate directions. On a third independent group, require the vector of command effects along each retained direction to have cosine agreement of at least 0.75 with the fitted effects. [Effect fitting and control comparison](wide_transfer/action_geometry_development.py)

Use the same short public history in four policies. Compare nearest-neighbor labels, a regularized quadratic label fit, and the same quadratic fit with commands chosen by the fitted effect geometry. A fourth policy randomly permutes the correspondence between commands and their effect vectors while preserving the vector set. The matched audit and assessment measure whether reproducing estimated physical consequences improves the released control with the same action supervision. Record how many directions pass verification before judging return. [Workflow](.github/workflows/wide-transfer-action-geometry.yml)

All 216 arms passed verification. The independent inventory cell table matched byte for byte, with some per-draw cosines differing by one last-place digit. In masked inventory, the checked geometry reached 0.883 return against 0.852 for quadratic labels and 0.449 for shuffled geometry. The nearest label rule reached 0.914. The geometry matched the teacher's exact command on only 34.8% of masked inventory decisions while achieving much of its gain. The geometry returned to retreat in all LunarLander conditions. For Rings, the third fold retained at most half a direction per draw on average, and quadratic labels gave the best return in all three regimes. [Verified action effect comparisons](wide_transfer/action-geometry-dev.csv) · [Nine workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47758070258)

## How much improvement was available in the sealed proposal banks?

Replay recorded candidate policies from the complete Boxoban, Job Shop, inventory, Hungarian rings, and continuous LunarLander cohorts. Use 32 draws per regime and family at the fixed offsets 3, 11, 19, and 27 in each block of 32. Verify the original source seals and interaction accounts before restoring candidates. Use 16 fresh reset seeds shared across every restored policy on each draw. Keep the Boxoban puzzle and Job Shop instance assigned to each original draw. [Checkpoint replay](wide_transfer/bank_headroom_study.py)

Compare the first bank, all candidates from completed fitting cycles in the current law's checkpoint window, and all candidates offered by the checkpoint even if proposed under a prior law. Include retreat in every pool. Report the released controller, a fixed candidate chosen on eight fresh resets and scored on eight others, and an optimistic selector that can choose a different policy for each realized reset using its actual return. The last value bounds how much a selector could obtain from that pool under the matched outcomes. A small hindsight gain indicates a supply gap that improving selection alone cannot close. These secondary assessments use the sealed learner's recorded proposals and independent replay. [Workflow](.github/workflows/wide-transfer-bank-headroom.yml)

All 800 replay draws passed verification, including all inventory records reproduced byte for byte. In LunarLander, every pool had hindsight return 0.25 in all five regimes. Job Shop hindsight reached at most 0.484 on this cohort. Boxoban's hindsight return stayed between 0.25 and 0.391. Masked inventory had released return 0.481, hindsight 0.717, and independently scored fixed selection 0.707 from its available pool. Under the demand change, inventory reached 0.928 hindsight using all offers and 0.430 using only fresh offers. Stochastic Rings showed a corresponding contrast of 0.695 and 0.559. Useful candidates were already available in those latter cases, including policies proposed before the change. [Verified bank replay](wide_transfer/bank-headroom.csv) · [Five workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47758647913)

## Which command disagreements change the eventual payout?

On six fresh development draws per family and regime in LunarLander, inventory, and Hungarian rings, fit a public-history action rule from 1,024 native action labels. On eight independent resets per draw, collect complete teacher and student trajectories. Sample four physical decisions uniformly from each trajectory, or all decisions if fewer than four occur. Replay the exact public prefix and vary the next action among the teacher's choice, the student's choice, and a uniformly sampled different command. Follow each intervention with the same native feedback policy. Verify prefix observations, commands, termination, and payouts before scoring the intervention. [Paired continuation comparison](wide_transfer/continuation_regret_development.py)

Report exact command agreement and the paired payout gap under both distributions of prefix histories. Weight each trajectory's sampled differences by its number of decisions when estimating total continuation loss. Comparing the two history distributions tests whether command mistakes become more consequential in the states the student itself reaches. The teacher has native state for this diagnostic. The student's input consists of public observations and the stated action labels. [Workflow](.github/workflows/wide-transfer-continuation-regret.yml)

All 3,407 matched interventions verified, with an exact replay of the inventory draw, branch, and cell files. The learner disagreed with the teacher 513 times on teacher histories. Each corresponding substitution preserved payout when the teacher took over again. On student histories, 27 of 954 disagreements changed payout under the same paired continuation. In LunarLander, individual observed changes were multiplied by long episode lengths, so the estimate varied more than the direct return difference. This motivates varying the length of the student-controlled prefix and measuring return differences in larger blocks. [Verified continuation comparisons](wide_transfer/continuation-regret-dev.csv) · [Nine workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47759538999)

## Can an earlier policy still earn a new certificate after a change?

Use the same five sealed families as the bank replay and a separate set of 32 draws per edited regime. Select offsets 5, 13, 21, and 29 in each block of 32. At the diagnostic midpoint 4,096 interactions after the hidden edit, use the learner's live policy and the proposals from fitting cycles that finished in the new law. Compare four slots filled by these policies with a bank whose fourth slot is the previously certified policy with the highest old gain bound when it offers a distinct candidate. The evaluator's change time determines this replay checkpoint. [Matched policy shortlist](wide_transfer/policy_recertification_development.py)

Use matching reset seeds to screen every slot, with up to 2,048 interactions, and test the selected policy in the new law on a fresh audit capped at 2,048. Independently score the audited policy for 24 further resets while preserving the registered task instance. The older candidate earns release only when the new audit produces a positive gain bound. The comparison isolates whether proposing an older complete policy helps within the same screening and certification budget. [Workflow](.github/workflows/wide-transfer-policy-recertification.yml)

All 1,280 arms verified, including exact replay of the inventory artifact. The historical slot raised inventory released return from 0.710 to 0.894 after the demand edit, from 0.402 to 0.608 after the goal edit, and from 0.422 to 0.593 after masking. The demand-edit point gain was 85.8% of exact oracle improvement on these replays. In stochastic Rings, released return rose from 0.553 to 0.645. Job Shop improved from 0.256 to 0.269 after the duration edit. Boxoban and LunarLander had equal returns in both arms. Of the 41 historical certificates in the three inventory regimes with higher return, 39 matched the policy live at the original recovery checkpoint. Presenting those earlier policies at the evaluator-selected midpoint improved the matched replay. The point estimates measure that replay with the known change time. [Verified recertification comparisons](wide_transfer/policy-recertification-dev.csv) · [Five workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47759867377)

## Can a support alarm identify a useful time to hand off control?

In six further development draws in each regime of inventory, Hungarian rings, and LunarLander, train the same public-history student from 1,024 expert command labels. Calibrate a public support alarm from the largest nearest-demonstration distance in 32 independent teacher episodes. Taking the maximum across complete episodes bounds the exceedance probability on exchangeable teacher episodes by 1 in 33. Apply the alarm to 16 new student trajectories per draw and use matching teacher traces to measure false alarms on fresh resets. [Handoff experiment](wide_transfer/handoff_timing_development.py)

For each student path, replay at nine equally spaced prefix lengths from none of the original decisions to all of them. Let the known teacher take over at each checkpoint. Compare the first support alarm with the same scheduled alarm times shuffled across the matched cohort, including schedules without alarms. Measure how often the clock actually initiates a handoff before the episode ends. The resulting profile locates when this teacher can preserve its return and when a support warning arrives too late. [Workflow](.github/workflows/wide-transfer-handoff-timing.yml)

All 864 matched resets verified, and the independent inventory shard matched byte for byte. In masked LunarLander, the teacher returned 0.969. Handoff after one eighth of the student trajectory gave 0.938, while handoff halfway gave 0.461. The 14 support-triggered handoffs left mean return at the student's 0.297, and the shuffled clock reached 0.313. In Rings, the teacher achieved return 1.000 from every scored handoff through seven eighths of the student trajectory, but the alarm never triggered. These comparisons measure losses that depend on when a controller intervenes and on whether its warning distinguishes the histories that need intervention. [Verified handoff curves](wide_transfer/handoff-timing-dev.csv) · [Nine workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47761169207)

## Can the learner’s own alarm trigger recertification in time?

Use a third set of 32 sealed draws per family and edited regime, at offsets 7, 15, 23, and 31 in each block of 32. Take the first guard, response-frequency, return, or distribution alarm after the initial checkpoint. Replay the recovery 4,096 interactions after that alarm with the proposals and certificates recorded by then. Compare the same four slots with or without a distinct historically certified candidate in the fourth slot. If the original recovery checkpoint arrives before a replay begins, include the original decision in both arms. [Alarm-driven replay](wide_transfer/alarm_recertification_development.py)

Advance the original hidden change law on the charged interaction clock throughout screening, the independent audit, and the guarded leases. The replay uses the first observed alarm to schedule these decisions. The evaluator uses the true edit time to count early alarms and audits that cross an edit. Score whether a new certificate is available at the original recovery checkpoint and whether the protected return and support checks kept it active. This tests the previously observed recertification benefit under a practical detection clock and actual remaining time. [Workflow](.github/workflows/wide-transfer-alarm-recertification.yml)

All 1,280 replay arms verified, including exact reproduction of the inventory shard set. Adding the older policy changed released return only in stochastic Rings, from 0.409 to 0.507. It produced six new historical certificates and raised checkpoint availability from 10 to 15 of 32 draws. In inventory the returns were identical between arms. All six first alarms in each of the demand and goal cohorts preceded the hidden edit. Two historical Job Shop policies earned certificates after the duration edit and neither remained active at the checkpoint. The midpoint gains depended on having a usable trigger and enough time to keep the acquired certificate active. [Verified alarm replay](wide_transfer/alarm-recertification-dev.csv) · [Five workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47761562070)

## Can controllable public targets help discover a first reward?

Use six new development draws per regime in LunarLander, inventory, Ball in Cup, and Reacher. Share the first 4,096 protected interactions. Spend up to 2,048 on ordinary exploration and use randomized four-step action pulses for most of the balance. Fit relationships between the public history at the beginning of a pulse and the observation four decisions later. Require a direction's command effects to agree with an independent episode fold. Sample exploration targets from the observed pulse trajectories without using the rewards. [Protected exploration comparison](wide_transfer/goal_free_exploration_development.py)

During the remaining budget, compare ordinary exploration, feedback aimed at those targets, and feedback using the same targets after shuffling the correspondence between commands and predicted effects. Measure the reduction in distance to targets, reward discovery, and independently audited released return. Each arm has a screen slot for a successful exploration controller or its compact proposal. These tests distinguish steering the observed system toward a target from discovering which targets pay. [Workflow](.github/workflows/wide-transfer-goal-free-exploration.yml)

All 216 arms passed verification. Independent inventory replay matched approvals, choices, and payouts, with numerical forecast measurements agreeing within floating-point tolerance. Feedback using the checked command effects made greater progress than shuffled effects in 11 of 12 conditions. It discovered no landing reward in any regime. Shuffling earned at least as much released return in all three Reacher and all three inventory conditions. Checked targeting improved Ball in Cup slightly relative to shuffling under stochastic dynamics and masking. The measured ability to steer a trajectory toward a sampled state did not reliably yield a better discovery policy. [Verified exploration comparison](wide_transfer/goal-free-exploration-dev.csv) · [Twelve workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47761985781)

## Which public readouts suffice for a known Cheetah planner?

Use the registered Cheetah action catalogue, goal, and deadline with 64 independent draws in stationary, masked, and stochastic regimes. Start each matched trial with eight common commands sampled from the declared actuator contrasts. Use the same native simulator plan search from the final prefix state and execute the selected sequence. Compare native state, propagation through the prefix from the public reset pose, correction using the current public pose, and correction using two consecutive poses to estimate visible velocities. The reconstructed arms start with zero velocity and set horizontal position to zero at reset. They estimate horizontal displacement by simulating the known intervening commands. The history arm also takes the horizontal velocity from that propagation because the pose readout omits horizontal position. [Public Cheetah comparison](wide_transfer/cheetah_public_witness.py)

Score task return and the reconstructed velocities and horizontal displacement at the planning decision. In the current-pose arm set velocity to zero at the planning decision. The known simulator and regime are supplied to all four arms. This complementary witness measures what public feedback makes feasible with those dynamics supplied separately from the learner. [Workflow](.github/workflows/wide-transfer-cheetah-public.yml)

All 768 arms passed verification, including a byte-for-byte masked observation shard. In stationary and masked conditions the native planner reached 64 of 64 targets. Public-reset propagation reached 38 targets, the pose-only correction reached 25, and the pose-history correction reached 46. Pose history reduced mean absolute velocity error at the planning decision from 1.275 with pose alone to 0.00179. In the stochastic regime, a single committed plan reached two targets from native state and four from pose history. The earlier native witness used repeated replanning for that regime. The new comparison isolates state reconstruction for one plan search and shows a substantial remaining execution gap even with small measured state error. [Verified public Cheetah scores](wide_transfer/cheetah-public-witness.csv) · [Twelve workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47762948779)

## Can protected action responses reveal a hidden edit in time?

Use eight fresh draws in every regime of inventory, Hungarian rings, Maze, and continuous LunarLander. Run short protected pulses with one terminal probe command per allowable action in each batch. Reset between pulses and use up to two preceding random commands before the probe command. Fit pooled and action-conditioned public response models on 16 stationary batches, and calibrate their residual scores on 32 additional batches. Compare those alarms with changes in the reset readout and in the payments from the same short probes. Record the calibration interactions as well as the later probe budget. [Protected monitoring comparison](wide_transfer/protected_monitor_development.py)

Run the calibrated alarms on a fresh 8,192-interaction stream with an arbitrary edit from interactions 3,073 through 4,095. Use the same anytime rank threshold for each individual alarm. For the combined reset and action-conditioned rule, allocate half of its threshold error budget to each score. Record false alarms, how many edits occur mid-episode, and whether the first alarm arrives within 1,024 interactions of an edit. Using the same protected information for every score tests whether conditioning on which action was taken improves detection without depending on the eventual reward. [Workflow](.github/workflows/wide-transfer-protected-monitor.yml)

All 800 scored arms verified, including an exact independent Rings shard. The combined rule detected every sensor edit within 1,024 interactions and detected 24 of 32 remappings within the same window. The pooled response and short-probe return rules detected zero remappings. Both combined and conditioned response rules detected all eight Lander wind edits and no dynamics edit in the other three families. Neither detected a goal edit. The combined rule had zero alarms on 32 stationary draws and zero before the edits in these cohorts. [Verified monitor cells](wide_transfer/protected-monitor-dev.csv) · [Sixteen workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47763337791)

## Can terminal observations guide reward discovery?

Use six new matched draws per regime in LunarLander, inventory, Ball in Cup, and Reacher. Keep the action-effect fits, feedback search, protected budget, and fresh audit from the public target comparison. Use three sources of exploration targets. Sample the end of a short probe, sample an observed native terminal state, or sample the same terminal pose with its measured increments set to zero. When the archive contains fewer than three native terminal examples, sample the short-probe targets in all arms. Rewards supply no selection signal for the targets. [Terminal target comparison](wide_transfer/terminal_targets_development.py)

For the steady terminal variant, identify public fields whose values correlate with the increment of a different field with magnitude at least 0.90 and the same sign in both protected episode folds. Use the fitted value at zero increment for those fields. Compare native reward discovery, candidate selection, fresh certificates, and released return on the matched assessment. Target groups may start at different distances, so the return and discovery comparisons are the common outcomes across arms. [Workflow](.github/workflows/wide-transfer-terminal-targets.yml)

All 216 comparisons passed verification. An independent inventory shard reproduced the discovery, certificate, and return results, with differences below $2\times10^{-15}$ in numerical forecast or progress fields. None of the 810 guided LunarLander probes earned reward. Most derivative fields identified in full observations were unavailable after masking, and adjusting terminal targets for steady motion produced no successful landings. Using the unadjusted terminal targets raised masked inventory mean released return from 0.762 to 0.781 and stationary Reacher from 0.301 to 0.320. Under altered inventory dynamics all arms reached 0.926. [Verified cells](wide_transfer/terminal-targets-dev.csv) · [Twelve workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47764040014)

## Can an early response alarm lead to a valid repair?

Take the archived certified initial policy on 32 further registered draws per family in the full Boxoban, Job Shop, inventory, Rings, and LunarLander cohorts. Use offsets 1, 9, 17, and 25 in each block of 32. Include draws without an initial certificate as abstentions. Replay the same resolved task instances and generate an arbitrary hidden edit during the protected probe stream. Compare the combined reset and action-response monitor with a combination of reset and short-probe return. Both use the same probes and error allocations. Report calibration cost and the availability of a policy to repair. [Detector-triggered replay](wide_transfer/observed_repair_development.py)

On the first alarm, collect eight new protected batches within the available time. Match old action meanings to the new responses using two separate four-batch comparisons. Propose a translation only when both comparisons identify the same assignment and support lower error than leaving the meanings as recorded. Screen any proposed translation alongside the original candidate, then require a positive fresh gain bound and monitor its lease until the fixed checkpoint. Measure timely alarms, translations, new certificates, and released return, including abstentions. This replay isolates triggered recertification of the previously learned candidate. [Workflow](.github/workflows/wide-transfer-observed-repair.yml)

All 1,600 replay outcomes passed verification, and the inventory artifact reproduced byte for byte. With conditional response monitoring, action remaps led to 23, 15, and 5 live repairs out of 32 draws in Rings, inventory, and Boxoban respectively. The reset-and-return control kept zero live after those remaps. Mean released return rose from 0.25 to 0.648, 0.475, and 0.367. The response monitor also detected all 11 available action-remap cases in Job Shop, but none yielded a valid repair. The observation mask in inventory gave 25 live recertifications, up from one. LunarLander supplied no initially certified policy in these draws. No changed-goal condition yielded a timely alarm from either monitor. [Verified cells](wide_transfer/observed-repair-dev.csv) · [Five workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47765284597)

## Do small pose errors change which Cheetah plan should be used?

Use 32 separate masked Cheetah resets to measure the initial planning-state error after an eight-command prefix. Compare the reconstruction from consecutive poses with the native state, accounting for horizontal position relative to the reset. Freeze a set of seven diverse observed error vectors, plus zero error. On 32 independent test resets, generate one or six candidate plans from the reconstructed pose history using the same native simulator search. Evaluate every plan on the same eight initial-state scenarios. [State uncertainty and plan selection](wide_transfer/cheetah_plan_uncertainty.py)

Compare choosing the largest predicted forward displacement, choosing the best minimum across the eight scenarios, and also requiring that minimum to reach the target before departing from retreat. Replay the plan candidates on independent matched simulators. Record cases where the nominal prediction crosses the threshold and the plan fails, as well as released return. Cap progress at the goal when comparing predicted and realized error because successful episodes end at the first crossing. The minimum here is a diagnostic based on sampled reconstruction errors. [Workflow](.github/workflows/wide-transfer-cheetah-plan-uncertainty.yml)

All 192 comparisons passed verification, with a byte-for-byte independent replay of one shard. Expanding nominal search from one plan to six increased mean capped forecast overestimation from 0.135 to 0.218. Ten of 32 nominal choices missed the goal at both budgets. On the six-plan pool, ranking by the minimum cut those misses to five of 32 and raised mean return from 0.766 to 0.883. Requiring the sampled minimum to reach the goal released 22 plans without a missed target, with mean return 0.766 after abstentions. The sample supplies no population-level 5% guarantee for those releases. [Verified cells](wide_transfer/cheetah-plan-uncertainty-dev.csv) · [Four workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47765419538)

## How often does the frozen explorer find reward with more protected experience?

Use four already disclosed numerical families, continuous LunarLander, Cheetah, Ball in Cup, and Reacher, with eight separate draws under stationary and masked observations. Start both arms with exactly the same 8,192 protected interactions and verify their trajectory hash. At each further block, one arm continues fitting its accumulated data and the other starts a fresh instance of the same learner. Both use the same simulator law and start-clock seed, which allows the realized sequence of episodes to differ once the actions differ. [Protected discovery study](wide_transfer/discovery_scaling_development.py)

Record the first episode that earns above-retreat reward using a task action and report cumulative discoveries by 8,192, 16,384, 32,768, and 65,536 interactions. After the first productive block use the same bank construction, protected screening, independent audit, and separate assessment in both arms. The additional interactions test discovery under different budgets in disclosed families. The original external budgets and registered outcomes still govern the held-out evaluation. [Workflow](.github/workflows/wide-transfer-discovery-scaling.yml)

All 32 continuous LunarLander runs reached the 65,536-interaction cap without earning any task reward. The stationary and masked cohorts used 24,826 episodes in total, including the shared initial blocks. Both explorer arms returned retreat on every draw. One complete LunarLander shard reproduced byte for byte. [Budget-scaling workflow](https://github.com/phierhager/rl-generalization/actions/runs/47766140624)

## Does searching for diverse feedback controllers help discover sparse reward?

Use eight new draws per disclosed family under stationary and masked observations in continuous LunarLander, Cheetah, Ball in Cup, and Reacher. Every arm first collects the same 8,192 protected interactions. Normalize public features and fit three endpoint-variation directions to the shared trajectories. Put actual endpoints in cells using the quartiles of the shared data along each direction. Use equal numbers of protected search opportunities and a total fit cap of 32,768 interactions. [Feedback discovery implementation](wide_transfer/feedback_discovery_development.py)

Compare the ordinary explorer, random feedback controllers, feedback controllers whose scores are mutated from an archive of diverse outcomes, and the same archive search with observations supplied from a fixed recorded trajectory at the current clock. The archive retains the highest observed reward in each cell and samples infrequently visited cells more often when choosing parents. Each search controller chooses a command every four decisions. Use any remaining fit interactions for the ordinary explorer. If a search candidate earned reward, screen it as an additional proposal, then require the usual independent gain audit. Measure first reward, archive diversity, the chosen candidate and released return. [Workflow](.github/workflows/wide-transfer-feedback-discovery.yml)

## Does live response repair transfer to new families?

Seal the continuing learner and its evaluation before selecting native tasks. Register BinPack, Breakout, and Fish Swim on fresh trajectories with the full change suite and refusal controls. The first engineering run stopped at a keyed-record adapter error in BinPack. Reading the six registered coordinates by name resolves that interface error while preserving the source freeze and the registered task law. The restarted workflow still uses separate engineering draws before the complete held-out cohort. [Freeze](WIDE_TRANSFER_LIVE_RESPONSE_FREEZE.md) · [Registry](WIDE_TRANSFER_LIVE_RESPONSE_PANEL.md) · [Held-out workflow](https://github.com/phierhager/rl-generalization/actions/runs/47768616239)

Use 64 separate resets per qualifying family and regime to measure feasible native-state return. In BinPack, prioritize valid placements that agree with the generator's hidden solution and use item volume when such a placement is unavailable. In Breakout, simulate the flight without a paddle to locate the next interception and compare the two legal bounces. In Fish Swim, plan with the native simulator and execute the first three command blocks before planning again. All three comparisons use the registered commands, deadline, payout and deployment law. Report separate simultaneous lower bounds on these controls' feasible return. The native controls serve as independent comparators and leave the held-out learner unchanged. [Native witness](wide_transfer/live_response_witness.py) · [Workflow](.github/workflows/wide-transfer-live-response-witness.yml)

All 960 native trials passed verification, with a byte-for-byte independent replay of stationary Breakout. The controller hit the Breakout target on every trial in all five regimes, giving a simultaneous lower return bound of 0.925. In BinPack, it achieved positive gain on all 64 draws in four regimes, with a lower return bound of 0.908 in each. Under placement noise it earned gain on 33 draws, with a lower bound of 0.455. The Fish Swim controller reached the target once per regime, which leaves the attainable gain unresolved in all five regimes. [Verified native comparisons](wide_transfer/live-response-witness.csv) · [Fifteen workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47769379808)

Use the complete registered draws to count reward discovery, candidate availability and value, initial certificates, live exposure before edits, timely alarms, repair attempts, repair certification, and recovery release. Compare an upper bound on released gain with a lower bound on native feasible gain. The upper bound uses both the independent assessed returns and the probability of having a live release. Allocate 0.05 jointly across all three bounds and all qualifying cells. A ratio below 0.80 establishes a shortfall even when the exact optimum is unavailable. The frozen primary evaluation continues to apply its original gain and harm thresholds. [Stage and oracle comparison source](wide_transfer/live_response_mechanisms.py)

## How much of sparse reward discovery is reaching a useful starting state?

Collect one native-control path on each of 32 further reset draws in each new family and regime. Use the independent native controllers already specified. For paths that improved on retreat, replay the first zero, two, four, six or seven eighths of their commands. In a paired arm, permute the same prefix commands using the same initial reset. Then use the same sequence of eight randomized continuations at each prefix length. Stop at terminal outcome or the registered deadline and record whether the prefix leaves a live continuation, how often the suffix earns reward, and total realized return. This simulation comparison conditions on a known feasible path and gives the suffix no native information. [Prefix intervention comparison](wide_transfer/prefix_discovery_witness.py) · [Workflow](.github/workflows/wide-transfer-prefix-discovery-witness.yml)

All 4,800 matched draw records passed verification, with a byte-for-byte replay of stationary Breakout. In Breakout, 17 of 1,280 continuations earned reward from the reset. After half of a feasible path, 320 succeeded. After seven-eighths, all 1,280 succeeded. Permuting the same seven-eighths prefix left 46 continuations alive and 38 earned reward. In BinPack, seven-eighths of the feasible path left 41 of 1,128 continuations with any gain and mean return 0.277. Shuffling that prefix yielded gain on 87 continuations and mean return 0.301, with 378 live continuations. Fish Swim supplied no positive-reward witness path in this separate cohort. [Verified prefix comparisons](wide_transfer/prefix-discovery-witness.csv) · [Fifteen workflow artifacts](https://github.com/phierhager/rl-generalization/actions/runs/47769964859)

## Can a longer native search establish attainable Fish Swim gain?

Compare the short receding controller with known-model search over all remaining decisions on 16 independent reset draws per regime. Supply the original registered Fish Swim controls, horizon and payout in both arms. Generate candidate sequences from pulses, oscillations and steady actuations, then recombine and mutate the lowest-cost sequences. The full-horizon planner uses the native MuJoCo rollouts to compare target distance and uprightness and replays the chosen sequence on the actual simulator. Record the forecast arrival and actual payoff. This additional feasibility check uses more native planning and leaves the registered learner and oracle upper bound intact. [Full-horizon native control](wide_transfer/fish_feasibility.py) · [Workflow](.github/workflows/wide-transfer-fish-feasibility.yml)
