# Turn randomized policy comparisons into anytime gain evidence

For a frozen pair of policies with a shared public prefix, independent randomized assignment gives a score $Z\in[-2,2]$ with mean equal to the baseline-relative return difference. The forecasts contributing to the score may be misspecified. With fixed predictor inputs and the two complete policy choices held constant, the randomization identity still holds. [Randomized prefix method](OFFLINE_RANDOMIZED_PREFIX_COMPARISON.md)

For either direction of improvement, take the mixture of products of $1+\lambda Z/2$ over a frozen set of nonnegative bets bounded below one. Under a null of nonpositive conditional mean, each product is a nonnegative supermartingale. Use half the 5% test error in each direction and stop at the first threshold crossing. That guarantee concerns the direction of gain within the current protected evaluation law. Candidate fitting remains upstream of these fresh randomized outcomes, and harm still requires its own independent evidence and transport assumptions. The constant and contextual arms receive the same assigned policies and outcomes.

Use engineering draw 2288699 and fresh disclosed draws 2288700–2288711 in stationary, dynamics and objective laws of graph cut and spectrometry. At 64, 128, 256 and 512 protected randomized resets count sign certificates, the reserved interaction cap until the first certificate, and sign agreement with the independently measured return contrast. At 256 resets require a ten-point increase in correct certification among fitted comparisons with a reference effect of at least five points, and at most one additional incorrect certificate in that cohort. Before a certificate the policy chooser retains the additive alternative. Report the ordinary comparison benefit, opportunities with an unresolved gain sign, and the cost of the independent reference assessment. [Implementation](wide_transfer/prefix_gain_certificate_development.py)

## Reproduced results

| Protected resets | Correct certificates among 37 material comparisons, constant | Correct certificates, contextual | Mean gain from the resulting choice, constant | Mean gain, contextual |
| --- | ---: | ---: | ---: | ---: |
| 64 | 3 | 3 | 71.55% | 72.14% |
| 128 | 10 | 13 | 73.39% | 73.76% |
| 256 | 13 | 18 | 73.92% | 75.10% |
| 512 | 19 | 23 | 74.99% | 75.51% |

At 256 resets the contextual score raised the correct certification fraction by 13.51 points. Neither arm issued a certificate that disagreed with the independent reference sign in a material case. Most fitted cases still had no sign certificate at that budget. The mean reserved cap was 31,427 interactions for contextual adjustment and 32,632 for the constant adjustment. Mean gain across the 69 fitted comparisons improved by 1.18 oracle points at that checkpoint. The gain evidence applies within the protected randomized comparison. Live harm needs independent evaluation. [Per-budget records](wide_transfer/prefix-gain-certificate-development.csv)

All 576 arm-by-budget rows reproduced byte for byte with SHA-256 `b8dfa1dd448d092cdeb486761a189195db72372b979cfd09858501cb672ca7f8`.
