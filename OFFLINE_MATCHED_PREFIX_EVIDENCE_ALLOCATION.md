# Reuse a short policy comparison within the fitting allowance

An independent six-reset comparison reduced the disclosed selection regret by 0.91 points compared with the stronger fixed evidence strategy. The observed return contrast accounted for nearly the whole lift. That comparison charged six extra resets. Test whether recycling those trials inside the original 24-reset allowance improves the fitted policy at the same cost. [Protected residual comparison](OFFLINE_COUNTERFACTUAL_RESIDUAL_ALLOCATION.md)

Use the same 24 initial fitting resets and the same direct-policy shortlist. Spend the first six additional resets on three returns for the incumbent and three for the first local change. If the measured lift reaches five points of normalized gain, finish the existing direct comparison and reuse the six outcomes already collected. If the measured lift falls below five points, use the remaining 18 resets for new randomized terminal data. Keep the first six policy comparison outcomes out of the terminal fit. When the shortlist contains no change, spend all 24 resets on terminal fitting. Score the fitted policies on independent resets. The initial comparison influences evidence allocation, and the separate assessment measures the resulting complete policy.

Use engineering draw 2280899 and fresh draws 2280900–2280915 for the five ordinary laws of disclosed load dispatch, packet triage and censored forecasting. Use the same 48 fitting resets and 32 independent assessments for each strategy. Compare the adaptive allocation with the original direct and terminal fits and with an 18-reset terminal fit that reserves the first six resets for the shared comparison. Require a one-point mean gain lift over the stronger fixed 48-reset strategy, five-point per-family preservation against that strategy, and a smaller regret than giving up six randomized trials without selecting a follow-up. Measure actual paid fitting charge and the separate evaluation cost. [Implementation](wide_transfer/matched_prefix_evidence_allocation.py)

## Results

The adaptive fitting rule reached 81.77% of oracle improvement at the fixed-law point estimate, compared with 81.96% for direct comparisons, 81.55% for terminal fitting and 80.96% for the shorter terminal control. All four strategies had equal paid fitting charge on every draw. The one-point lift criterion failed. The adaptive rule preserved mean gain within five points of the strongest fixed strategy in each family and reduced regret by 0.82 points relative to the shorter control. [Matched observations](wide_transfer/matched-prefix-evidence-allocation-dev.csv)

| Disclosed family | Direct gain | Full terminal gain | Shorter terminal gain | Adaptive gain | Adaptive direct choices |
| --- | ---: | ---: | ---: | ---: | ---: |
| Load dispatch | 82.69% | 86.97% | 86.10% | 86.00% | 3 of 80 |
| Censored forecast | 92.10% | 92.88% | 92.55% | 92.45% | 3 of 80 |
| Packet triage | 71.10% | 64.80% | 64.22% | 66.87% | 27 of 80 |

In packet triage the first screened change sent 53 of 80 histories to terminal fitting despite the larger group-average gain from the complete direct shortlist. A follow-up reuses the direct screen outcomes across policies that took the exact same commands. [Shared-trajectory protocol](OFFLINE_SHARED_LOCAL_POLICY_EVIDENCE.md)

All 240 scored records reproduced byte for byte with SHA-256 `9d63154423a34702575f1e103ec60184f8312922106272863a4a0c3d6385eeda`.
