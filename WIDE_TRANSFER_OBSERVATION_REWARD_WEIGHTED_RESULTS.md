# Reward-weighted credit reached near-oracle gain with aligned evidence

The fresh comparison passed four of six gates. Reward-weighted fitting passed the witness-aligned diagnostic in both target edits. The primary task-independent rule missed the gain and preservation gates. Its mean gain reached 80% in eight of 20 ordinary cells and 90% in none. These are fixed-law protected assessment scores. [Registered protocol](WIDE_TRANSFER_OBSERVATION_REWARD_WEIGHTED_DEVELOPMENT.md) · [Hosted report](https://github.com/phierhager/rl-generalization/actions/runs/49773256666/artifacts/16986263179) · [Verdict](wide_transfer/observation-reward-weighted-development-verdict.json)

| Observation edit | Balanced logger, return fit | Balanced logger, reward-weighted fit | Primary screened fit | Witness-aligned return fit | Witness-aligned reward-weighted fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parcel sorting | 0.67% | 11.45% | 8.73% | 44.80% | 99.11% |
| Record linkage | 13.19% | 20.49% | 19.54% | 24.11% | 98.10% |

The two credit rules share the same fitting log within every comparison. On witness-aligned data, the reward-weighted longer fit improved by 54.31 oracle points in parcel sorting and 73.99 points in record linkage. Both policies exceeded the 80% diagnostic target using their recorded behavior and terminal payouts. The logger in these arms used evaluator-supplied action structure. [Matched arm records](wide_transfer/observation-reward-weighted-development-arms.csv)

For the task-independent primary rule, the short screen chose the reward-weighted candidate in two parcel draws and eight record-linkage draws out of 12. Screening cost 870 and 726 interactions, respectively. Those improvements over the matched return fit were 8.06 and 6.35 oracle points. The earlier short-history return fit earned 10.66% in parcel sorting and 14.07% in record linkage. The fixed secondary arm using short-lag coordination and longer reward-weighted history earned 47.41% and 23.80%, respectively. [All scored cells](wide_transfer/observation-reward-weighted-development-cells.csv)

The screen chose the weighted candidate in 25 of 240 ordinary histories. The largest preservation-cell decline against the same-data return fit was 0.58 points. All five preservation failures came from the comparison with the earlier short-lag and short-history fit. Stationary parcel sorting supplied the largest drop, 20.35 points. The fixed choice of acquisition and representation therefore constrained the screened frontier even where the screen protected matched-data performance. [Scored preservation comparisons](wide_transfer/observation-reward-weighted-development-cells.csv)

The weighted selection lost against its paired return fit in two of those 25 histories. Across all draws, choosing the higher independently assessed score in each pair would have added 0.67 oracle points on average. That hindsight choice would have reached only 11.45% in the nominated parcel edit and 21.08% in record linkage. The ceiling of the fitted candidate pair was the larger shortfall in both cells. [Matched screen decisions](wide_transfer/observation-reward-weighted-development-selection-matches.csv) · [Selection by condition](wide_transfer/observation-reward-weighted-development-selection-cells.csv)

All fitting charges matched, all 912 unavailable-protection arm records refused before spending an interaction, and the protected assessment recorded zero raw losses. [Full verdict](wide_transfer/observation-reward-weighted-development-verdict.json)

## Reproduction

All 14 hosted jobs succeeded at `55dbb851b9a6ae5ca2f5eb89076f47e2faf04d33`. All 13 signed source archives rebuilt the three hosted report files exactly. An independent execution of the frozen roster reproduced all 5,616 scientific records and 468 engineering records byte for byte. The report ZIP SHA-256 was `b6ca8e02b78546170a38ea874630b1b16a35a0c04700eb4cfd9c43d374e1c03c`. [Hosted workflow](https://github.com/phierhager/rl-generalization/actions/runs/49773256666) · [Signed sources](wide_transfer/observation-reward-weighted-development-signed-sources.csv) · [Verification](wide_transfer/observation-reward-weighted-development-verification.json)
