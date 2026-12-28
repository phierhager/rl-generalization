# Complete cycles recovered gain through terminal cleanup

The complete-cycle learner recovered 71.43% of oracle gain after a dynamics edit and 73.13% after an observation edit in the padded ternary task. The strict learner released zero gain in both. The paired lower lifts at both late clocks exceeded 58 points. Both edited conditions fell short of the registered joint 80% gain and 5% harm target. Five of eight gates passed. [Registered protocol](WIDE_TRANSFER_COMPLETE_CYCLE_REPLY_PROTOCOL.md) · [Verified verdict](wide_transfer/complete-cycle-reply-panel-verdict.json)

| Padded condition | Symbolic initial approvals | Repairs by early / final | Early gain | Sampled late gain | Final gain | Final gain lower bound | Conditional harm upper bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stationary | 198/256 | 0 / 11 | 75.12% | 88.87% | 88.93% | 78.82% | 3.98% |
| Dynamics edit | 198/256 | 0 / 192 | 0.00% | 71.00% | 71.43% | 58.95% | 4.54% |
| Observation edit | 198/256 | 6 / 199 | 2.21% | 73.07% | 73.13% | 60.74% | 4.63% |

The padded learner attempted symbolic discovery in all 256 draws per law. Under the missing interior anchor, both arms declined on every draw in both laws. Both padded adverse variants withdrew in every draw by the final clock. Their conditional harm upper bounds were 5.19% and 5.16% with 186 and 187 exposed draws and zero observed raw losses. Both arms recorded zero raw operating losses, paid losses and scope failures throughout the study. [Condition and arm data](wide_transfer/complete-cycle-reply-cells.csv)

| Failed gate | Verified result |
| --- | --- |
| Padded joint 80% | Final point gains in the two edits were 71.43% and 73.13%. Neither cleared 80% at either late clock. |
| Alignment preservation | All 768 aligned paired histories had equal clock scores and cumulative gain. With 256 paired draws the registered lower bound at exact parity was −5.37 points against a −5-point margin. The same bound first clears that margin at 276 draws. |
| Harm | The two padded adverse conditions had 186 and 187 exposed draws. Their conditional bounds exceeded 5%, with zero observed raw losses. The registered tail requires at least 194 exposures at zero losses. |

The preservation gate exposed an underpowered design choice for testing equality at the chosen margin. The registered result keeps the original threshold. The gain shortfall remains at the point-estimate level, and the early gain leaves substantial repair work unresolved.

All 42 jobs succeeded at assessment commit `dda243e5e031cddab32b5173378c882b3c9faed2`. The registration lock SHA-256 is `e088712450c13aeb0c12fe6599759fb3650a5fa55c00278c423dcacbde415490`. The 40 authenticated scientific shards covered 2,560 paired histories. Independent assembly reproduced all three report members byte for byte, and all 30 independent replays matched exactly. The report ZIP SHA-256 is `d9a4e911d5fa125b7255df8e53feb355cbb357d621609ba3c2040fbe9e331ae2`. [Workflow](https://github.com/phierhager/rl-generalization/actions/runs/49461549259) · [Hosted report](https://github.com/phierhager/rl-generalization/actions/runs/49461549259/artifacts/16841604692) · [Signed sources](wide_transfer/complete-cycle-reply-signed-sources.csv) · [Assembly receipts](wide_transfer/complete-cycle-reply-source-receipts.csv) · [Independent replays](wide_transfer/complete-cycle-reply-independent-replays.csv) · [Verifier](wide_transfer/verify_complete_cycle_reply_report.py)
