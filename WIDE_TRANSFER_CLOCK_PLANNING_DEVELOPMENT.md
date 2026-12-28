# Test the value of longer planning with the return fit held fixed

Test planning depths of one, four, sixteen and the full remaining horizon in the disclosed parametric-mode and delayed-latch tasks. Give all planners the same 20 randomized protected fitting episodes, eight independent delay-selection episodes, and fitted clock-harmonic terminal-return model. Keep current-state reconstruction fixed. Assess each candidate on 32 independent protected episodes using matched resets. These are fixed-law proposal checks. No change enters the registered contextual-delay workflow. [Implementation](wide_transfer/clock_return_lookahead_development.py) · [Matched planning records](wide_transfer/clock-return-lookahead-development.csv)

| Disclosed condition | One step | Four steps | Sixteen steps | Full horizon |
| --- | ---: | ---: | ---: | ---: |
| Parametric modes, mean across five laws | 68.92% | 68.56% | 68.66% | 68.68% |
| Latch exchange, mean across five laws | 74.97% | 79.15% | 78.75% | 76.10% |
| Latch dynamics edit | 87.85% | 89.59% | 86.95% | 75.55% |
| Latch observation edit | 64.53% | 65.36% | 62.39% | 61.61% |

In latch dynamics, the learned model predicted 65.40% gain at four steps and 68.36% at the full horizon. Independent gain fell by 14.04 points over the same change in planning depth. The mean one-step modal accuracy was 99.43%. Prediction errors in common one-step outcomes and errors relevant to choosing a long-horizon policy can have different rankings. Absolute model forecasts underestimated independent gains in this condition, even as the long planner selected a model-favored policy with a worse outcome. [Per-draw forecasts and returns](wide_transfer/clock-return-lookahead-development.csv)

## Supply the true compact-state transition to the planner

In fresh disclosed draws, replace the empirical transition probabilities used for planning with the exact transition kernel for the compact state. Retain the inferred observation delay, current-state reconstruction and terminal-return coefficients. The supplied compact kernel includes the reset profile and relay state in parametric control, and the target transition and register slip in the latch. It does not supply the continuous parametric state or the reward objective. [Transition substitution](wide_transfer/clock-return-transition-substitution-development.csv)

| Disclosed condition | Empirical four steps | Empirical full | Supplied four steps | Supplied full |
| --- | ---: | ---: | ---: | ---: |
| Parametric modes, mean across five laws | 70.08% | 70.23% | 70.14% | 70.27% |
| Latch exchange, mean across five laws | 78.19% | 75.31% | 80.53% | 82.28% |
| Latch dynamics edit | 88.98% | 80.64% | 89.02% | 88.98% |
| Latch observation edit | 62.05% | 57.93% | 73.56% | 77.46% |

Accurate compact-state dynamics recovered 8.34 points of full-horizon gain in the latch dynamics edit and 19.53 points in the observation edit. The same substitution recovered 0.04 points on average in parametric control. The parametric relay class omits continuous state that can matter for the optimal decision. In latch exchange, transition estimation matters even with the same return fit and controller inputs. [Previous policy class enumeration](WIDE_TRANSFER_EXCITATION_FOLLOWUP_DEVELOPMENT.md)

Independent executions reproduced all 640 planning-depth records on draws 2267800–2267815 and all 1,280 substitution records on draws 2267900–2267915. Neither comparison recorded a scope failure. Their SHA-256 digests are `4bf08c9d25d05edab4701c8b2ca36cf34bc4f7764d049b44c9b383980565cf0c` and `a8c3c5e86ccd0607cc175c6ff290d91a96ae07420d4eeeb4a694caff398da720`. Live admission, adaptation, and transfer require separate tests.
