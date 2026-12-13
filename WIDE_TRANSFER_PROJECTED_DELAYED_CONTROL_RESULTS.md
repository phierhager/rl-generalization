# Validated numeric fields supported near-oracle thermal control

All 78 jobs passed. The independent audit verified 76 source archives, 9,728 paired draws, 19 engineering histories, and 38 scientific replays. All three report files reproduced byte for byte. The report SHA-256 is `b17c7c2b764367e768aa5fa8d9a56ef444d2d7fd1b5e181728adbe8f4fdf681d`. [Registration](WIDE_TRANSFER_PROJECTED_DELAYED_CONTROL.md) · [Hosted report](https://github.com/phierhager/rl-generalization/actions/runs/49167961684/artifacts/16699012321) · [Signed sources](wide_transfer/projected-delayed-control-signed-sources.csv) · [Independent replays](wide_transfer/projected-delayed-control-independent-replays.csv)

| Ordinary thermal law | Categorical delayed gain | Numeric gain | Numeric gain lower bound | Paired lower lift | Conditional harm upper bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stationary | 68.22% | 93.91% | 90.08% | 22.92 points | 1.92% |
| Swapped thermal targets | 67.69% | 94.07% | 90.23% | 23.59 points | 1.92% |

Both arms reused the same 112 authenticated transition logs and checked the same command delay. The numeric learner admitted on all 512 draws per ordinary law, charging about 16,730 interactions including fitting and admission. This is a comparison of nominally fixed environments with separate structural selection, validation, and policy assessment. [Cells](wide_transfer/projected-delayed-control-cells.csv)

All nine gates passed. The recoding left the command delay identifiable on all 512 draws, while the numeric field check rejected every draw. The upper bound on validating a projection under recoding was 1.92%. Both arms then used the categorical policy, reaching 68.22% gain with a 1.92% conditional harm upper bound. Both adverse thermal laws admitted all 512 numeric offers, with 93.60% gain and zero observed harmful assessments. No other family validated the numerical model. All scope and refusal checks passed. [Registered decision](wide_transfer/projected-delayed-control-verdict.json)
