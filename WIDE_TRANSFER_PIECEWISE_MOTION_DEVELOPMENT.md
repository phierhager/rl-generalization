# Can a locally switching motion model recover the missing forecast?

The event learner found recurring boundaries in the sampled held-out rail runs. Its single-chart and short-history models never passed the eight-step forecast check in those replays. The rail's rebound changes the velocity law at contact. This development trial isolates the prediction problem by supplying the public motion coordinates from two now-disclosed systems, the rail and the slosh process. It uses fresh simulated trajectories from their motion primitives. [Rail protocol](WIDE_TRANSFER_EVENT_MOTION_EXTERNAL.md) · [Motion models and rollout comparison](wide_transfer/piecewise_motion_development.py)

Fit a global affine model and a model with three local fits. For the latter, iteratively fit the central 85% of the transition residuals to estimate free motion. Use its predicted next coordinate to select a local fit. Candidate thresholds come from fixed quantiles of training predictions. Select the coordinate, thresholds and model family on separate eight-step forecasts. Use recorded actions and the same initial observation for each forecast. In the masked conditions, the state consists of current position and its most recent displacement, computed from two observations. No speed measurement is used there.

Score on new trajectories with independently drawn actions and with each action held for three steps. Error is eight-step mean squared prediction error divided by persistence error. The previous chart check accepted an error ratio at or below 0.10.

| Disclosed rail condition | Global affine error | Selected error | Passes, affine → selected |
| --- | ---: | ---: | ---: |
| Ordinary dynamics, full state, independently drawn actions | 0.1480 | 0.0147 | 0 → 8 of 8 |
| Ordinary dynamics, position history, three-step actions | 0.2337 | 0.0385 | 0 → 8 of 8 |
| Changed dynamics, full state, three-step actions | 0.2231 | 0.0491 | 0 → 8 of 8 |
| Changed dynamics, position history, independently drawn actions | 0.2043 | 0.0909 | 0 → 6 of 8 |

Across all rail conditions, 62 of 64 selected models passed the prediction check, compared with zero global affine models. In slosh, 37 of 64 selected models passed, including only 10 of 32 with three-step actions. Selection chose a switching model in every draw in both systems. A second execution reproduced all 128 records exactly. [All forecast cells](wide_transfer/piecewise-motion-development-dec14.csv)

The comparison is conditional on the motion coordinates and an available within-episode trajectory. It removes discrete commitment reward, representation discovery, online recertification and the release decision from the experiment. It establishes that the rail forecast failure can arise from the fitted dynamics class even when the motion coordinates are available. The slosh result shows that accuracy under the acquisition command schedule leaves a substantial gap under sustained commands. A subsequent protected experiment can test whether the learned switch improves controller quality and whether the forecast check detects this shift before release.
