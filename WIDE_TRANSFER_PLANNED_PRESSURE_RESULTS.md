# Repeated pressure checks eliminated rail release in both adverse fixtures

All 74 jobs passed. Independent verification authenticated 72 sources covering 9,216 paired draws. All 18 engineering histories, 36 scientific replays, and all three hosted report files matched byte for byte. The report SHA-256 is `0025154646fe69dee3df0d5d80b7dc89aa6cbff984fb0a292e189766e5a33a79`. [Registration](WIDE_TRANSFER_PLANNED_PRESSURE.md) · [Hosted report](https://github.com/phierhager/rl-generalization/actions/runs/49160546162/artifacts/16695926559) · [Signed sources](wide_transfer/planned-pressure-signed-sources.csv) · [Independent replays](wide_transfer/planned-pressure-independent-replays.csv)

| Adverse law | Standard releases | Repeated releases | Repeated conditional harm upper bound |
| --- | ---: | ---: | ---: |
| Rail, aliased | 2 / 512 | 0 / 512 | No releases |
| Rail, misdirected | 2 / 512 | 0 / 512 | No releases |
| Reservoir, aliased | 47 / 512 | 33 / 512 | 25.93% |
| Reservoir, misdirected | 55 / 512 | 39 / 512 | 22.43% |

Both ordinary rail cells retained all 512 releases and exactly matched their standard-pressure gain in the independent assessment. Repeated pressure offered 93.73% mean gain under stationarity and 93.73% after the objective edit, with 89.90% gain lower bounds and 1.92% conditional harm upper bounds. The additional screen cost about 3,350 charged interactions per ordinary rail admission. Both rail adverse cells refused release for every planned policy. [Cells](wide_transfer/planned-pressure-cells.csv)

The adverse clearance and conditional harm gates still failed in the reservoir. Its lower release counts widened the conditional harm upper bounds. No unconditional endpoint events were observed across the primary cells, and the unconditional upper bounds were 1.92%. Ordinary preservation, verified scope, refusal, and both rail joint 80% conditions passed. These fresh tests support the stronger check for the high-cardinality rail fallback. The compact transition learner and the original admission remain the control paths for compact logs in the next qualification. [Registered verdict](wide_transfer/planned-pressure-verdict.json)
