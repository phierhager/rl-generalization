# Six protected returns selected between two terminal-credit fits

Fit a trajectory-covariance policy and a conditional-action-covariance policy to the same 24 or 48 protected randomized episodes. Randomly interleave three fresh complete protected resets per policy. Choose the conditional fit only when its screen mean improves on the empirical fit by at least 3.5% of the authenticated room between the reference floor and the payout ceiling of one. Evaluate both frozen policies on 24 additional independent protected resets. [Selection procedure](wide_transfer/protected_covariance_selection_development.py) · [Covariance estimators](OFFLINE_PREDICTABLE_TERMINAL_CREDIT.md)

There are 384 matched comparisons on fresh disclosed identities across four families, three laws and two budgets. The selected policy averaged 62.29% of oracle gain. The two fixed policies averaged 58.12% and 57.50%, and the larger assessed value within each matched comparison averaged 62.79%. The screen selected the conditional fit in 126 cases. The selection matched or beat both fixed condition means in 18 of 24 family-law-budget conditions, including all three 24-reset buoyancy cells. The six protected comparisons cost a mean 698 interactions. No independent assessment recorded a raw loss in this scoped comparison. [Matched assessment records](wide_transfer/protected-covariance-selection-development.csv)

| Disclosed condition | Fixed empirical | Fixed conditional | Protected selection |
| --- | ---: | ---: | ---: |
| Optical-trap dynamics, 24 fitting resets | 45.80% | 50.59% | 52.78% |
| Optical-trap dynamics, 48 fitting resets | 62.56% | 57.93% | 64.51% |
| Fermenter dynamics, 48 fitting resets | 75.25% | 71.19% | 76.98% |
| Buoyancy objective, 24 fitting resets | 32.55% | 42.49% | 43.22% |
| Buoyancy objective, 48 fitting resets | 43.32% | 46.67% | 48.52% |

Selection localizes model uncertainty to the two complete proposed decisions. Fresh protected returns measure the practical difference between the estimates in the current law. A selected policy still needs separate gain and pressure admission before operating. All 384 rows reproduced byte for byte with SHA-256 `b3b08cf810f96095afaecee043484f5c5961bbaec88615ef922c8c4cb3169853`.
