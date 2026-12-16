# Wider memory probes left a return-credit gap

The fixed-law experiment passed four of eight gates. Balanced memory-lag exploration missed the record-linkage gain gate and both preservation gates. Witness-aligned acquisition passed the fitting-payoff gate in both target cells. The longer terminal-return fit missed its required record-linkage gain even on those logs. All 14 hosted jobs succeeded. [Registered protocol](WIDE_TRANSFER_OBSERVATION_MEMORY_LAG_DEVELOPMENT.md) · [Hosted report](https://github.com/phierhager/rl-generalization/actions/runs/49769660606/artifacts/16985031621) · [Full verdict](wide_transfer/observation-memory-lag-development-verdict.json)

| Observation edit and fitted representation | Pooled logger | Short-lag coordination | Balanced lags | Witness-aligned diagnostic logger |
| --- | ---: | ---: | ---: | ---: |
| Parcel sorting, short history | 0.73% | 17.14% | 7.97% | 56.22% |
| Parcel sorting, longer history | 0.73% | 2.89% | 3.15% | 44.71% |
| Record linkage, short history | 14.15% | 16.21% | 16.82% | 20.19% |
| Record linkage, longer history | 14.95% | 14.91% | 13.57% | 23.00% |

For the longer record-linkage representation, balanced logs lost 1.38 points against pooling and 1.35 against short-lag coordination. The balanced logger also lost 9.17 points to the short-lag logger in parcel sorting with the short-history fit. It missed preservation in five other cells. The largest decline was 30.31 points with the longer fit in stationary parcel sorting. The primary comparison reused the earlier terminal-return regressor in every arm. [All scored cells](wide_transfer/observation-memory-lag-development-cells.csv) · [Matched gains and evidence](wide_transfer/observation-memory-lag-development-arms.csv)

Witness-aligned acquisition raised mean fitting gain to 33.04% in parcel sorting and 35.18% in record linkage. The best task-independent mean fitting gains were 12.58% and 10.10%, respectively. With these better-directed records, the longer record-linkage return fit improved by 8.06 points over the best task-independent logger at the same depth. The registered diagnostic required 15 points. This separates acquisition of profitable trajectories from assigning their payoff to the decisions needed on a new episode. [Diagnostic comparisons](wide_transfer/observation-memory-lag-development-verdict.json)

Fitting charges matched across arms. All 624 unavailable-protection arm records refused at zero spend, and protected assessments recorded zero raw losses. These were fixed-law return and policy-quality comparisons inside the protected assessment scope. [Evidence and charge records](wide_transfer/observation-memory-lag-development-arms.csv)

## Forecast error on independently assessed policies

Replay the fitted return formula along each realized assessment history. This supplies the actual public observations and commands to the fit. In witness-aligned record linkage, the longer return model forecast 194.29% of available improvement on the policy it selected, which achieved 23.00%. Its mean forecast exceeded the oracle improvement on all 12 draws. The same fitted model forecast 45.67% for the witness-labeled policy on its realized histories, which achieved 99.35%. The fitted ranking reversed the assessed ranking. [Signed-outcome calibration replay](wide_transfer/observation-memory-lag-development-calibration.csv)

The corresponding parcel forecasts were 153.06% for the selected longer return policy and 48.87% for the witness-labeled policy, with assessments of 44.71% and 99.09%. With task-independent balanced logging in record linkage, the corresponding return-only forecast was 43.17% against 13.57% assessed. These errors remain when the model receives the realized assessment histories. The replay reproduced the original signed treatment records and produced 336 policy comparisons. [Replay implementation](wide_transfer/observation_memory_lag_calibration.py)

## Reproduction

The hosted workflow ran at `c0c03f696916ae00f4b0f7e3af140d4d181a106b`. Independent assembly authenticated all 13 source archives and reproduced the three report files exactly. All 3,864 scientific records and all 322 engineering records reproduced byte for byte. The hosted report ZIP SHA-256 was `1667bf0c65035ba12f3aa7c05589085196e3d6833181bf30ae3761e188c02cc3`. [Hosted workflow](https://github.com/phierhager/rl-generalization/actions/runs/49769660606) · [Signed sources](wide_transfer/observation-memory-lag-development-signed-sources.csv) · [Independent verification](wide_transfer/observation-memory-lag-development-verification.json)
