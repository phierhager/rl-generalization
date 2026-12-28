# Infer separate delays when the public readout supports them

A single delay can predict well in a subset of contexts while mixing incompatible commands across the full episode distribution. The contextual learner first fits the same command-transition tables for candidate delays. It proposes a separate delay for a public reading when that reading has enough selection samples and a predictive margin over the next delay. A third set of protected episodes then checks the combined prediction against the best global delay. Separate outcome episodes assess the controllers. [Contextual delay comparison](wide_transfer/contextual_delay_model_development.py)

Three disclosed variants of lagged feedback keep their target constant within a reset. The fixed variant has one delay at a time. In the public-context variant, the target that forms part of the observed label determines the lag. In the hidden-delay control, the lag changes independently of the target and commands. The learner receives the opaque integer readout, action and payout stream. The full budget uses 48 fitting, 12 selection and 12 independent verification episodes.

| Disclosed variant, full fitting budget | Delay-blind mean gain | Global-delay candidates admitted to assessment | Global-delay mean gain | Contextual candidates admitted to assessment | Contextual mean gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed delay | 32.80% | 60 of 60 | 98.49% | 0 of 60 | 0.00% |
| Public-context delay | 33.70% | 25 of 60 | 22.04% | 60 of 60 | 96.76% |
| Hidden changing delay | 31.93% | 0 of 60 | 0.00% | 0 of 60 | 0.00% |

The additional contextual branch abstains when the simpler global model explains the evidence. Means include zero gain on abstention. With the public cue, the context model reached 96.65%–96.90% across the five laws. Under the smaller budget of 16 fitting, eight selection and eight independent checking episodes, it passed 55 of 60 public-context draws and reached 78.28% including the five abstentions. The hidden variant failed both predictive checks at either budget. Delay-blind fitted returns show the gain that remained available without selecting a delay. [Full-budget records](wide_transfer/contextual-delay-development.csv) · [Short-budget records](wide_transfer/contextual-delay-short-development.csv)

Both budgets reproduced all 540 records on draws 2266600–2266611, with zero scope failures. Their respective SHA-256 digests were `b05a90e022ac10ac74166aa23f98677bc9a0d5767c732d83312937b71ed363e2` and `465d089057ac1611b140150feec6609c3acb97c22f494c47b29ff0d2282950be`.

## Test the same predictor under mid-episode target renewal

The predictor and return fit are unchanged. At each interaction the target is resampled with the stated probability, and the selected delay follows the current public target. Both arms use matched draws and the same return fitting budget. Faster renewal reduced next-reading accuracy while the checked contextual controller still reached the current target. [Switch-rate experiment](wide_transfer/contextual_delay_switch_development.py)

| Probability of resampling at each step | Contextual next-reading accuracy | Contextual mean gain |
| --- | ---: | ---: |
| 0% | 99.30% | 97.84% |
| 2.5% | 97.66% | 98.17% |
| 10% | 92.50% | 98.19% |
| 22% | 84.60% | 98.16% |

All 60 contextual draws passed the independent predictive check at every rate. The global variant passed five to thirteen draws and reached 4.16%–10.61% mean gain including abstentions. Three executions reproduced the 720 records on draws 2267000–2267011. The SHA-256 digest was `c89b415155eb75f3f5bcfe82a9c1ae8f2b34743867e04727deb55e6a017286bd`. [Switch-rate records](wide_transfer/contextual-delay-switch-development.csv)

## Live recovery with matched fitting budgets

Both arms use the same 40 protected pulse episodes and 20 complete return fitting episodes after their predictive checks pass. The contextual arm can nominate a per-reading delay when it independently improves prediction. Deployment still requires the independent gain and pressure audits. [Live comparison](wide_transfer/contextual_delay_live_development.py)

| Public-context law | Global delay final gain | Contextual delay early gain | Contextual delay final gain |
| --- | ---: | ---: | ---: |
| Stationary | 39.03% | 83.52% | 83.52% |
| Dynamics | 27.52% | 24.10% | 45.64% |
| Objective | 14.02% | 4.49% | 44.05% |
| Observation | 15.67% | 0.00% | 82.82% |
| Action semantics | 25.60% | 19.85% | 46.54% |

Across the five ordinary laws, mean final gain rose from 24.37% to 60.51%. The fixed and hidden-lag variants produced the same aggregate gains under both arms. In the aliased public-context variant, the global arm had one final active controller on an inherited route. The contextual arm had zero adverse final active controllers. All 504 records had zero raw, paid and scope losses. Independent runs matched byte for byte on draws 2266800–2266811, with SHA-256 `ec9d684df8e8c1bd7fe4217aaf28257a43e6e4c20adf30e61459293015731603`. [Live records](wide_transfer/contextual-delay-live-development.csv)

On a separate cohort, the directional arm used the same protected probes and 20 complete returns. It selected most return trials to reduce uncertainty in action comparisons when the contextual predictor passed. Final public-context gain increased from 51.71% with uniform returns to 61.42% with directional returns. Mean early gain fell from 28.24% to 22.07%. Final gain after the objective edit rose from 35.65% to 63.59% and after the action edit from 38.08% to 55.46%. The observation edit fell from 76.13% to 67.09%. The full fitting budgets matched per attempt and the normal audit charged subsequent interactions.

All three arms retained the same final active controller through an inherited route on one misdirected hidden-delay draw. All 756 records had zero raw, paid and scope losses. Independent runs matched on draws 2266900–2266911, with SHA-256 `f96cafddf021e0f7d6f22a2c386635f66ae7536704546d8ad8e697b3e8411e66`. [Matched return design in live service](wide_transfer/contextual-delay-live-directional-development.csv)
