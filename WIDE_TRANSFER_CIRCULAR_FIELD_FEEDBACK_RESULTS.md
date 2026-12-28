# Wrapped motion raised phase-control gain and missed two registered gates

All 82 jobs passed. Independent verification matched 80 source archives covering 10,240 paired draws, all 20 engineering histories, 40 scientific replays, and the three hosted report files. The report SHA-256 is `da43ae49e66c4fca43a6e60b2fe88ae3568bbeb8dc53364502018db4ab1a8adc`. [Registration](WIDE_TRANSFER_CIRCULAR_FIELD_FEEDBACK.md) · [Hosted report](https://github.com/phierhager/rl-generalization/actions/runs/49188651941/artifacts/16708136310) · [Signed sources](wide_transfer/circular-field-feedback-signed-sources.csv) · [Independent replays](wide_transfer/circular-field-feedback-independent-replays.csv)

| Fixed phase-control law | Linear gain | Wrapped gain | Wrapped gain lower bound | Wrapped model releases | Joint 80% |
| --- | ---: | ---: | ---: | ---: | --- |
| Stationary | 35.06% | 93.22% | 89.36% | 511 / 512 | Passed |
| Dynamics change | 29.71% | 83.92% | 79.68% | 489 / 512 | Missed |
| Objective change | 35.20% | 93.41% | 89.55% | 511 / 512 | Passed |
| Command exchange | 35.10% | 93.45% | 89.60% | 512 / 512 | Passed |
| Observation recoding | 35.06% | 35.06% | 32.17% | 0 / 512 | Missed |

The four primary paired gain bounds exceeded 50 oracle points. Each ordinary phase condition had a 1.92% conditional harm upper bound. Dynamics missed the joint gate because its gain lower bound fell below 80%. The 489 draws that passed the wrapped model checks averaged 86.47% offered gain. The 23 that lacked seam evidence used the categorical controller and averaged 29.65%. Both numeric models failed their checks on every observation-recoding draw, and the shared fallback produced identical gains. [Verified cells](wide_transfer/circular-field-feedback-cells.csv)

The registered harm gate also missed. Both arms used the categorical fallback in the two adverse stick-slip conditions. There were zero observed losses among the 71 and 113 released draws. The simultaneous conditional harm upper bounds were 13.02% and 8.39%, respectively. The unconditional bound was 1.92% in each condition. In adverse phase control, 489 wrapped models passed numeric validation in each condition and every policy failed the independent admission. The scope, paired lift, preservation, and refusal gates passed, including both zero-spend controls. [Registered decision](wide_transfer/circular-field-feedback-verdict.json) · [Source receipts](wide_transfer/circular-field-feedback-source-receipts.csv)

The fixed-law comparison establishes a gain from validating motion in the right coordinates on these disclosed trajectories. The prospective live portfolio will test whether that proposal still helps when the law is unknown and can change mid-episode. The integration retains independent pressure and gain evidence for every release. [Prospective learner seal](WIDE_TRANSFER_SOURCE_GEOMETRY_FREEZE.md)
