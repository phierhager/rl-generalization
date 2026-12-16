# How much of a composed correction survives its scope checks?

Use every two-cue proposal in the signed engineering artifacts for draw 1151199. Five proposals qualify. Keep their commands, predecessors, and public readings fixed. Reconstruct the exact time, command and live-evidence key for each changed decision. Compare that key with pooling across time for follow-up commands sharing the fitted cue, command and live evidence. Keep the predecessor's scope keys in both replay arms. [Original engineering artifacts](https://github.com/phierhager/rl-generalization/actions/runs/48745346527) · [Replay code](wide_transfer/feedback_scope_replay.py)

Use 384 independent simulator resets to estimate the joint distribution of unscoped paths and raw losses for each proposal. Forecast a scope fitted from sixteen episodes with two benign observations required per key and any raw loss vetoing the affected keys. On 384 separate resets, replay the counterfactual return that results when the guard retains each possible prefix of the proposed deviations and then uses the reference. Integrate those returns over the fitted guard's prefix probabilities. [Scope calculation](wide_transfer/scope_path_coverage.py)

| Engineering proposal | Both corrections with time keys | Both corrections with cue keys | Expected raw gain with time keys | Expected raw gain with cue keys |
| --- | ---: | ---: | ---: | ---: |
| Reconnaissance Blind Chess, action edit | 58.83% | 96.88% | 0.479 | 0.584 |
| Kite trim, dynamics edit | 44.00% | 80.46% | 0.511 | 0.617 |
| Kite trim, action edit | 96.87% | 100.00% | 0.698 | 0.706 |
| Kite trim, misdirected challenge | 42.89% | 77.08% | 0.503 | 0.604 |
| Bond percolation, dynamics edit | 60.92% | 100.00% | 0.509 | 0.617 |

All five proposals had zero raw loss in the sampled rollouts of either guard. Pooling can still make harmful ages eligible when outcome effects vary within a cue, as the exact verification fixture shows. These results describe selected engineering policies under stable post-edit laws. A prospective test would need fresh families, a separate whole-policy audit, and monitoring under arbitrary-time edits to measure whether cue pooling transfers. [Replay data](wide_transfer/feedback-scope-engineering.csv) · [Time-specific fault fixture](wide_transfer/tests/test_scope_path_coverage.py)
