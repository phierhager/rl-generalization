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
