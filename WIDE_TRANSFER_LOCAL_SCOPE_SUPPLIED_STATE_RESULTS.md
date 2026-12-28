# Supplied public state recovered most of the phase-control gap

Supplying the known public state raised protected phase terminal gain from **43.32% to 74.88%** of oracle improvement. The paired lift was **31.55 points**, with a simultaneous interval of **27.31 to 33.84**. The supplied-state teacher reached **80.26%**, matching the guarded witness on all 256 draws. The phase teacher recovery gate passed. The terminal fit remained 5.38 points below the witness, with a lower bound of −8.45 points on the difference, so the registered terminal recovery gate failed. [Frozen protocol](WIDE_TRANSFER_LOCAL_SCOPE_SUPPLIED_STATE.md) · [Hosted report](https://github.com/phierhager/rl-generalization/actions/runs/50562020255/artifacts/17339857415)

| Condition | Action-history terminal gain | Supplied-state terminal gain | Paired lift and simultaneous interval | Supplied-state teacher | Guarded witness |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase observation recoding | 43.32% | 74.88% | +31.55 [+27.31, +33.84] | 80.26% | 80.26% |
| Packet observation recoding | 61.33% | 58.82% | −2.52 [−5.98, +1.10] | 88.60% | 88.67% |
| Thermoelastic dynamics | 75.74% | 82.05% | +6.31 [+2.75, +9.49] | 60.78% | 60.78% |

The exact phase guard ceiling on these fresh vocabularies was 80.24%, with a range of 77.91% to 82.08%. The terminal fit recovered about 85% of the point gain available above the action-history fit and below the guarded witness. The original terminal objective can extract substantial phase-control credit from 96 logged episodes once it receives the relevant state. Transfer of automatic state discovery to unfamiliar environments remains open. [Exact guard calculation](OFFLINE_PHASE_READING_GUARD_LIMIT.md) · [Registered cells](wide_transfer/local-scope-supplied-state-cells.csv)

A later engineering comparison recovered the same phase decision coordinates from a disclosed protected log using readings and commands. It checked every calibration pulse and verified the decision directions before considering a new policy assessment. [Checked state discovery](OFFLINE_CHECKED_CYCLIC_READOUT.md)

Thermoelastic terminal gain reached 82.05%, with an absolute lower bound of 79.26%. Its paired lower lift of 2.75 points fell below the registered five-point requirement. Packet gain did not clear the lift threshold and retained a 29.85-point gap to the guarded witness. The registered two-condition lift gate and overall outcome failed. All three full-witness 95% gates passed. The tested state coordinates were supplied for diagnosis and all outcomes came from protected evaluations. [Registered verdict](wide_transfer/local-scope-supplied-state-verdict.json)

All 26 GitHub Actions jobs passed. The 24 scored archives contained 768 matched draws and reproduced the hosted report byte for byte. Independent execution reproduced the three engineering cases and both endpoints of each scored shard, for 51 exact replays. [Workflow](https://github.com/phierhager/rl-generalization/actions/runs/50562020255) · [Source receipts](wide_transfer/local-scope-supplied-state-signed-source-receipts.csv) · [Independent replays](wide_transfer/local-scope-supplied-state-independent-replays.csv) · [Verification](wide_transfer/local-scope-supplied-state-verification.json)
