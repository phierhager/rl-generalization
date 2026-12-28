# Test uncertainty in the predicted advantage of the chosen policy

In the wave reversal development assay, a short fit passed its held-out return-prediction check on eleven of twelve draws. The chosen maps averaged 52.40% of oracle improvement compared with 68.42% for the constant-action comparison. A longer fit raised the map result to 94.84%. The relevant error is the forecast along the optimized policy's action substitution. A model can predict complete returns across random programs and still rank that substitution incorrectly. [Fitting-budget comparison](WIDE_TRANSFER_LIVE_RETURN_MAP_DEVELOPMENT.md)

## A candidate-level check

On fresh draws 2237600–2237611 across the four now-disclosed families, compare 36 and 72 randomized fitting maps. After the preceding forecast screen, form a feature contrast between the nominated table and the measured best constant. The contrast weights each substituted action by the observed frequency of its public context. On the fitting covariance, calculate the residual scale times the square root of the contrast's regularized leverage. Measure whether the estimated advantage remains positive after subtracting 1.645 times this directional error. Refit the contrast separately on two interleaved reset folds and take the smaller penalized advantage. Evaluate the same nominated table and screened constant on independent paired reset streams. [Implementation](wide_transfer/return_map_error_budget_development.py) · [Complete development records](wide_transfer/return-map-error-budget-development.csv)

The nominee and its observation partition are selected from experimental data. The fitted residual and leverage score are therefore diagnostic. They assume the observed frequencies are informative about the new policy's occupancy and leave structural misspecification to the independent outcome check. A positive score nominates a candidate for measurement. Deployment still uses its independent full-policy safety audit.

## Did the directional check improve selection?

Sixty-six candidates changed at least one context's command. Twenty-three lost over five points of independently assessed oracle gain relative to the screened constant. Every changed map had a positive pooled predicted margin. Screen the candidates retrospectively at the same count selected by the two-fold criterion. The table reports the realized gain difference on the selected development draws.

| Selection at 19 candidates | Lost more than five points | Mean gain difference |
| --- | ---: | ---: |
| Lowest global held-out forecast error | 5 / 19 | +1.00 points |
| Largest predicted advantage | 12 / 19 | −8.49 points |
| Largest pooled directional score | 12 / 19 | −6.23 points |
| Positive directional score in both reset folds | 3 / 19 | +13.98 points |

At the short budget the fold check selected six of 30 changed maps, with two losing more than five points. At the longer budget it selected 13 of 36 maps, with one such loss. Eighteen of the 19 selected cases were wave control. The evidence supports further testing of stability in the chosen return direction. It leaves cross-family risk calibration, sparse families with no candidate contrast, and the 5% operating-harm target open.
