# Forecasting contacts in mixed observation coordinates

The disclosed rail forecast study supplied the position axis used to locate a switch in motion. This follow-up instead supplies an invertible mixture of the two observed coordinates. For masked trajectories those coordinates are position and its most recent displacement. The learner receives the transformed readings and applied commands. Only the simulator uses the mixing matrix. [Earlier forecast comparison](WIDE_TRANSFER_PIECEWISE_MOTION_DEVELOPMENT.md) · [Reproduction](wide_transfer/rotated_motion_development.py)

Whiten the observed coordinates using the fit-only covariance. Compare a switching model that splits only along the whitened axes with a model that can also learn a split direction. The additional directions come from the covariance of predicted positions with large one-step residuals and a fixed angular grid. Choose the direction and thresholds by eight-step prediction error on separate episodes. Test on fresh independent commands and on three-step command holds.

| Mixed-coordinate test | Axis splits with error at most 10% of persistence | Directional splits with error at most 10% of persistence |
| --- | ---: | ---: |
| Rail, independently drawn commands | 25 of 32 | 32 of 32 |
| Rail, three-step actions | 20 of 32 | 31 of 32 |
| Slosh, independently drawn commands | 31 of 32 | 30 of 32 |
| Slosh, three-step actions | 18 of 32 | 25 of 32 |

The rail improvement survived both full and position-history readouts. In the mixed slosh test with three-step command holds, more directional forecasts cleared the threshold, but mean normalized error rose from 0.103 to 0.129 with full readings and from 0.108 to 0.129 with position history. The threshold and mean expose different behavior in the error distribution. All 256 result rows reproduced exactly. [Forecast records](wide_transfer/rotated-motion-development-dec14.csv)

This development comparison learns a forecast under linear observation mixing. It supplies the observation dimensions and isolates the continuous transition primitive. Learning the goal, ranking candidates through the forecast, and validating a policy in a new environment remain separate experiments.
