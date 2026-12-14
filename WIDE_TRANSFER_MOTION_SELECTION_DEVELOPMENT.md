# Search can amplify motion-model error

This disclosed comparison tests whether a forecast improvement keeps its value when a planner searches over many command sequences. It uses the rail and slosh motion primitives, with the position and motion coordinate supplied. The planner optimizes a known terminal capture score. Dynamics fitting and candidate decisions use no true outcome from the assessment bank. These reduced simulators use no operating release, model-discovery or protected-admission interface. [Motion fit](WIDE_TRANSFER_PIECEWISE_MOTION_DEVELOPMENT.md) · [Candidate-bank experiment](wide_transfer/motion_selection_development.py)

Use eight fit draws per dynamics law, separate chart selection trajectories, and 24 assessment contexts per draw, horizon and command schedule. Compare eight- and sixteen-step plans with either independently sampled commands or four-step bursts. Nest search sizes 1, 8, 32 and 128 within each candidate bank. The reference holds its command. Score the candidate and reference on four common noise sequences, and use the highest nonnegative measured gain in the same bank as the benchmark for the gain fraction. This benchmark is a finite-bank estimate of the improvement available at each context.

## Held-out risk depends on how the planner selects a candidate

For the selected local motion chart, expanding search from 1 to 128 candidates raised mean baseline-relative optimism from 0.010 to 0.152 in rail and from 0.002 to 0.068 in slosh. The corresponding affine biases changed from 0.155 to 0.569 and from −0.042 to 0.404. The optimization effect persisted after the local chart substantially reduced trajectory forecast error.

Calibrate a 95th-percentile signed return margin from the other mechanism. A marginal margin uses all candidate errors in development. A selection-conditioned margin uses errors from the winners under the same search budget. Both operate at the matching horizon and command schedule, pooled across source dynamics laws. Release the forecast winner when its gain exceeds the margin.

| Local model and margin at search size 128 | Rail harmful releases | Rail mean gain | Slosh harmful releases | Slosh mean gain |
| --- | ---: | ---: | ---: | ---: |
| Positive point gain | 92 of 1,345 | 0.526 | 26 of 1,326 | 0.652 |
| Marginal error | 60 of 1,241 | 0.526 | 7 of 1,226 | 0.647 |
| Error after selection | 40 of 1,142 | 0.517 | 0 of 721 | 0.409 |

The selection-conditioned margin retained 78.7% of the available rail gain in the finite bank and 43.7% in slosh, averaging the fractions across conditions. It still exceeded 5% observed conditional harm in three of eight rail conditions. Its worst rail condition reached 8.50%. This failure occurred with changed dynamics, sixteen-step plans and four-step bursts. [The 384 search and margin cells](wide_transfer/motion-selection-development-dec14.csv)

## Disagreement scaling and pooling

A second experiment uses fresh fit and assessment seeds. Two charts trained on disjoint trajectory folds supply a candidate-specific scale. The scale is the largest change in predicted baseline-relative gain between the main model and either fold model, plus 0.05. Calibrate the signed error divided by this scale on the other motion mechanism. Compare matched absolute margins, matched scaled margins, and a single pooled scaled margin across horizons, bursts and search budgets.

| Search size 128, local models | Rail observed harm | Rail available gain retained | Slosh observed harm | Slosh available gain retained |
| --- | ---: | ---: | ---: | ---: |
| Absolute error, matched contexts | 31 of 1,113 | 78.60% | 0 of 795 | 64.88% |
| Disagreement scale, matched contexts | 5 of 852 | 64.34% | 0 of 856 | 70.32% |
| Disagreement scale, pooled contexts | 5 of 895 | 66.72% | 0 of 935 | 76.22% |

Over all local-model budget and horizon cells, the pooled scale's worst observed harm rates were 4.17% in rail and 1.12% in slosh. Its Brier scores were 0.096 and 0.098, compared with 0.081 and 0.076 for matched absolute error. The affine rail models still recorded harmful releases above 5% in several conditions. A single scaled cutoff helped restrict observed harm after the model class improved, and some of that restriction cost gain. The table reports empirical harm rates in development. Contexts sharing a fitted chart and nested search bank can share errors. [The 384 disagreement and pooling cells](wide_transfer/motion-gain-margin-dec14.csv)

## Ranking by conservative gain

The first two experiments ranked candidates by predicted gain before applying a margin. A third experiment used separate fresh cohorts for ranking, post-selection calibration and assessment. Estimate a ranking penalty from the 95th percentile of scaled errors over all training candidates in the other mechanism. Select the candidate with the largest predicted gain minus that penalty times disagreement. Then compute the release cutoff from independently selected calibration candidates in the other mechanism. Pool calibration across both source dynamics laws, both horizons, both command schedules and all four search budgets. The nominal control uses the same independent calibration procedure after selection on predicted gain.

| Search size 128, local models | Rail available bank gain | Rail harmful releases | Slosh available bank gain | Slosh harmful releases |
| --- | ---: | ---: | ---: | ---: |
| Nominal ranking with pooled release check | 67.34% | 8 of 943 | 71.48% | 0 of 883 |
| Conservative ranking with pooled release check | 81.11% | 14 of 1,124 | 83.39% | 0 of 1,027 |

Conservative ranking expanded the gain returned under the cutoff by 13.77 percentage points in rail and 11.91 in slosh. Across the eight rail conditions at search size 128 its worst observed conditional harm was 3.09%. The affine rail model remained above 5% in seven of eight conditions. The result isolates a candidate-selection effect within the two disclosed simulators. It uses a finite candidate-bank benchmark, supplied coordinates and empirical harm measurements with shared fits. Independent safety bounds and transfer to new environment families are still open. [The 256 conservative selection cells](wide_transfer/motion-conservative-selection-dec14.csv) · [Reproduction](wide_transfer/motion_conservative_selection_development.py)
