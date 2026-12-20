# Executed-action history improved packet control

Adding executed-action history raised protected terminal-fit gain in packet observation control from **36.93% to 61.38%** of oracle improvement. The paired gain was **24.45 points**, with a simultaneous interval of **20.03 to 27.63**. Phase control's teacher and terminal fits stayed near 46% and 43%. The prespecified phase recovery and control preservation gates failed. [Frozen protocol](WIDE_TRANSFER_LOCAL_SCOPE_ACTION_HISTORY.md) · [Hosted report](https://github.com/phierhager/rl-generalization/actions/runs/50560600486/artifacts/17339665211)

| Condition | Reading-history terminal gain | Action-history terminal gain | Paired lift and simultaneous interval | Reading-history teacher | Action-history teacher | Guarded witness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Garnet command remapping | 60.68% | 57.58% | −3.11 [−6.36, +0.32] | 97.88% | 97.88% | 97.88% |
| Packet observation recoding | 36.93% | 61.38% | +24.45 [+20.03, +27.63] | 88.38% | 88.38% | 88.53% |
| Phase observation recoding | 43.59% | 43.47% | −0.12 [−3.26, +3.03] | 46.31% | 46.28% | 80.18% |

Both phase teacher gates failed. Its paired teacher lift was −0.03 points [−3.17, +3.12], and the teacher remained 33.90 points below the guarded witness. Phase terminal gain missed the five-point lift and 80% gain gates. Packet terminal lift cleared five points and its gain remained below 80%. Garnet terminal preservation failed because its paired lower bound fell below −5 points. The control teacher preservation and all three 95% witness gates passed. [Registered cells](wide_transfer/local-scope-action-history-cells.csv) · [Registered verdict](wide_transfer/local-scope-action-history-verdict.json)

The packet teacher nearly matched the guarded witness with either representation. Action history helped the same terminal-return objective produce better decisions under that guard. In phase control the teacher's persistent deficit motivates supplying the correct public state as a diagnostic, using the same terminal objective and guard to measure how much of the remaining gap is attributable to representation. [Exact phase guard limit](OFFLINE_PHASE_READING_GUARD_LIMIT.md)

All 26 GitHub Actions jobs passed. The 24 scored archives contain 768 matched draws. The protected source archives reproduced the hosted report byte for byte. Independent execution reproduced all three reserved histories and both boundaries of each scored shard, 51 exact replays in total. [Workflow](https://github.com/phierhager/rl-generalization/actions/runs/50560600486) · [Signed source receipts](wide_transfer/local-scope-action-history-signed-source-receipts.csv) · [Independent replays](wide_transfer/local-scope-action-history-independent-replays.csv) · [Verification](wide_transfer/local-scope-action-history-verification.json)
