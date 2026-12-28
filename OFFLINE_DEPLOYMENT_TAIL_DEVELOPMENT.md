# Check calibration at the deployment threshold

The confirmatory studies measured average prediction quality and frontier forecasts. This retrospective analysis asks whether the same archived predictions identify candidates that are safe enough to deploy. It independently verifies each signed archive and reproduces the archived Brier scores before examining the deployment threshold. [Error-budget archive](https://github.com/phierhager/rl-generalization/actions/runs/47524824900/artifacts/15935245048) · [Signed-audit archive](https://github.com/phierhager/rl-generalization/actions/runs/47527207268/artifacts/15936150952) · [Native-coordinate archive](https://github.com/phierhager/rl-generalization/actions/runs/47528574021/artifacts/15936781268)

Apply the original 5% forecast harm limit and 0.005 predicted gain requirement to every frozen audit candidate. Among eligible candidates in each case, choose the largest predicted displacement, breaking ties by predicted gain and then candidate identity. Use the independently measured raw outcomes already in the archives. These retrospective choices supply point rates on the recorded cohorts. [Reproduction](confirmatory/risk_tail_diagnostics.py) · [Deployment-tail cells](confirmatory/risk-deployment-tail-development.csv) · [Calibration by measured gain sign](confirmatory/risk-sign-components-development.csv)

| Archived predictor and family | Harm among all eligible candidates | Mean forecast for maximum-displacement choices | Harm among maximum-displacement choices |
| --- | ---: | ---: | ---: |
| Signed audit, branching | 0 / 742 | 3.34% | 0 / 256 |
| Signed audit, damped control | 301 / 828 | 4.18% | 58 / 127 |
| Native-coordinate blend, damped control | 16 / 48 | 4.72% | 6 / 13 |
| Native-coordinate blend, Minari pendulum | 11 / 75 | 1.12% | 3 / 15 |

The damped-control signed audit forecast 18.26% harm across all candidates and observed 19.24%. Its eligible candidates had 36.35% observed harm. Maximizing forecast displacement raised that to 45.67% and produced negative mean gain. The disagreement predictor on the native damped-control cohort had 2.82% observed harm over all eligible candidates and 6.29% among eligible candidates with measured unsupported mass. Maximizing its forecast displacement raised harm to 10.53%. Ties account for most of the small native-forecast Brier disadvantage on Minari, while the 5% decision threshold still yields harmful releases.

## Calibrate errors over whole candidate banks

Use only the original development outcomes from other families to calibrate the error allowance. Take each candidate's frozen pre-calibration gain, subtract its measured gain, and divide by its registered error budget. For a dataset maximum, keep the largest standardized discrepancy over its candidates. For a nomination, fix the largest-displacement candidate before testing its bound, then keep the largest error among those nominations from the same dataset. Use the 95% split-conformal order statistic with one statistic per dataset. Compare both with a rule that uses the largest estimate across source families. That source-by-source rule has an infinite bound if any represented source has fewer than 19 datasets. [Reproduction](confirmatory/selection_calibration_development.py) · [Selection results](confirmatory/selection-risk-tail-development.csv) · [Source residuals](confirmatory/selection-risk-sources-development.csv)

The rank construction can cover the recorded gain of a new candidate bank when its dataset statistic is exchangeable with the calibration statistics. Test this transfer assumption against the already disclosed families without fitting their outcomes. The centered forecasts reuse their gain columns for calibrated means in the report. This diagnostic independently verifies each original frozen candidate file and uses its fitting-stage point forecast for the residual calculation.

| Center and target family | Dataset-maximum coverage of measured gains | Harm among releases | Unsupported mass per case |
| --- | ---: | ---: | ---: |
| Signed audit, branching | 100.00% | 0 / 256 | 8.83% |
| Signed audit, damped control | 21.09% | 95 / 198 | 13.05% |
| Native-coordinate blend, branching | 100.00% | 0 / 256 | 9.02% |
| Native-coordinate blend, damped control | 73.83% | 0 releases | 0.00% |
| Native-coordinate blend, Minari pendulum | 81.25% | 1 / 9 | 0.79% |

The nomination-based allowance covered 15.63% of damped-control datasets on the signed-audit run. Every source-by-source estimate for targets outside Minari became infinite because only four public datasets were available for calibration. The branching development errors after centering were near zero under the exact model class. Those calibration errors were too small to cover the signed-audit discrepancies in damped control. A transferred allowance requires evidence about the calibration law in the decision-relevant directions of a new family.

## Does marginal action coverage identify policy safety?

Consider a two-command task with a fixed horizon and a public per-action credit. The reference alternates the commands, randomizing the first command, and returns 0.50. Always using the higher-credit command returns 0.80 in the invariant world. In a second world, two consecutive uses of that command can trigger a delayed deduction of 0.35. When the deduction is certain, the candidate returns 0.45. When it occurs on 12% of episodes, the candidate has expected gain 0.258 and harm probability 12%. The alternating reference and the single-command comparison that keeps taking the lower-credit command produce identical logs in all worlds. [Controlled calculation](wide_transfer/conditional_logging_gap.py)

Compare two logging schemes with identical action frequencies at every decision time. At a chosen rate $r$, the first uses the lower-credit command throughout on $2r$ of episodes and alternates on the rest. The second uses the higher-credit command throughout on $r$ of episodes, the lower-credit command throughout on $3r$, and alternates on the rest. Both have higher-credit command frequency $0.5-r$. Only the second supplies complete trajectories for the candidate. At zero relevant probe rate, its conditional action is unsupported at every decision after the first under the alternating log.

On the matching trajectories, require an exact one-sided harm upper bound of at most 5% and a bounded-mean lower gain bound of at least 0.005. Each test gets half of a 5% error budget. The audit uses observed complete returns and compares with the reference payout of 0.50. With no observed harm, 72 matching trajectories meet both criteria in this fixture. [Exact audit power](wide_transfer/conditional-logging-gap-dev.csv)

| Rate of relevant logged trajectories | Total episodes for 90% joint audit power in the invariant world |
| --- | ---: |
| 0% | No finite sample |
| 1% | 8,301 |
| 5% | 1,656 |
| 10% | 825 |
| 25% | 326 |

At those sample sizes, the audit's probability of releasing the policy with 12% harm is below 0.0031% in each nonzero-rate comparison. It never releases the policy in the deterministic loss world. The relevant trials cover the same temporal action pattern the deployed policy would use. Observing both actions individually, or observing repeats of the other command, leaves the delayed loss unidentified. [Reproducible calculation and horizon sweep](wide_transfer/conditional-logging-gap-dev.csv)

## Where does balancing distinct commands help a whole-policy audit?

Compare a uniform draw from a frozen policy bank with a logger that replays the compatible policies at each public history and samples uniformly from their distinct commands. The first design assigns probability $m/K$ to the actions of a factual path matched by $m$ of $K$ policies. The second assigns the product of the reciprocal branch counts along that path. A 50–50 reset mixture adds the two weighted path probabilities. Each factual action propensity is the ratio of the mixture's compatible path mass after that action to its mass before it. [Exact command odds](wide_transfer/contextual_logging_power.py)

Use the same 12-decision gain-and-harm audit in two 13-policy fixtures. In the first, twelve policies issue the same commands in the evaluated public context. In the second, one policy leaves the target path at each decision. The candidate needs every command on its complete path. The payoff and raw-loss laws are unchanged. [Reproducible power calculation](wide_transfer/contextual-logging-power.csv)

| Matching path structure | Uniform policy draw | Uniform distinct command | Half of each at reset |
| --- | ---: | ---: | ---: |
| Redundant on the public history | 1,074 resets | 160 resets | 282 resets |
| Successive divergences | 1,074 resets | 340,232 resets | 2,147 resets |

Entries are resets required for 90% probability of certifying the safe candidate. Uniform distinct commands increased target-path probability from $1/13$ to $1/2$ in the first fixture and reduced it to $1/4096$ in the second. The half mixture retains at least half of the uniform policy logging mass on any candidate path, including histories with sequential branching. In these six cases the chance of accepting the alternative candidate with 12% harm stayed below 0.0036%. These exact fixture results isolate contextual redundancy and sequential branching before measuring either on an external task. [Result rows](wide_transfer/contextual-logging-power.csv)

Replay the frozen control banks on independent target-policy rollouts in disclosed spin and linkage. Every certified bank had eight proposals. Across 924 native and 432 sparse-reading assessment histories, the uniform policy, uniform branch and half mixture each gave every realized target command path probability $1/8$. Their measured second moments for the importance-weighted gain score also coincided. The branch logger changed audit power in the constructed asymmetric trees. The realized decision trees of these certified role banks gave it no gain. [Native replay](wide_transfer/role-bank-logging-native.csv) · [Sparse-reading replay](wide_transfer/role-bank-logging-sparse.csv) · [Reproduction](wide_transfer/role_bank_logging_development.py)

## Measure missing support in logs that randomized single decisions

Restrict the available log to the passive and randomized fitting trials before the repeated-context study's whole-policy audit. On a disclosed cohort with live capped and repeating policies sharing the same fit, replay every logged command against its predecessor policy. All 8,300 fitting paths in the comparison changed at most one command. On independent assessments, measure paths where the released policy departs from the same predecessor at least twice. Such paths have zero probability under the fitted logging scheme. [Archived path and independent replay](wide_transfer/offline_repeated_path_support.py)

| Law | Matched policy pairs | Out-of-support reuse paths | Repeating policies improving over the predecessor | Repeating policies with positive pessimistic gain in the diagnostic |
| --- | ---: | ---: | ---: | ---: |
| Dynamics | 28 | 1,063 / 1,792 | 21 | 0 |
| Aliased | 19 | 877 / 1,216 | 19 | 3 |
| Misdirected | 28 | 901 / 1,792 | 21 | 0 |

For the pessimistic comparison, give the offline evaluator the measured candidate frequencies, the predecessor's measured value, and the returns of every path with at most one deviation. Allow the remaining terminal returns to range from zero to one. An alternative payoff law can place losses entirely on those unsupported paths while preserving all single-intervention logs. The measured unsupported mass exceeded 5% on 25 of 28 ordinary dynamics draws for repeating policies and 18 of 28 for capped policies. The three observed aliased raw losses in the repeating arm all occurred on unsupported paths. The comparison uses independently measured point frequencies and illustrates the information added by whole-policy intervention evidence. All 150 paired draw outputs and 18 numerical summaries reproduced while verifying the logged paths. [Paired path support](wide_transfer/offline-repeated-path-support-dev-draws.csv) · [Family summaries](wide_transfer/offline-repeated-path-support-dev-cells.csv)
