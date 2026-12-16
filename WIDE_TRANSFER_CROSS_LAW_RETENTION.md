# Check how often stationary gains survive an edit

Across 267 first-assessment families through the temporal-memory panel, 78 met the joint 80% oracle-gain and 5% harm criterion at both late clocks in stationarity. Only 21 of those 78 also passed after all four edits. Seventeen families met the joint stationary 90% criterion, and ten retained the 90% criterion after every edit. These are paired counts for the same learner and comparison within each family. They do not test early recovery or the other gates of full study qualification. [Source ledger snapshot](https://github.com/phierhager/rl-generalization/blob/3a8a154f45092fbaa7d1068705d6324e099bd3d1/wide_transfer/protected-research-ledger.csv) · [Reproducible analysis](wide_transfer/protected_law_retention.py)

## Families that first cleared their stationary target

| Subsequent test at both late clocks | Joint 80% from 78 stationary passes | Joint 90% from 17 stationary passes |
| --- | ---: | ---: |
| Changed dynamics | 31 / 78 | 12 / 17 |
| Changed objective | 27 / 78 | 13 / 17 |
| Changed observations | 38 / 78 | 15 / 17 |
| Changed action meanings | 51 / 78 | 16 / 17 |
| All four edits | 21 / 78 | 10 / 17 |

At the 80% level, 70 of the 78 stationary qualifiers met the harm bound under every ordinary edit. Forty-nine of those 70 missed the gain target on at least one edit. In the objective edit alone, 44 met the harm bound and missed the gain target. Across the whole snapshot, 21 of 267 families met joint 80% in all five ordinary laws at both late clocks. The paired table makes adaptation after an objective or dynamics change a harder requirement than stationary qualification on this collection.

The 78 stationary qualifiers came from 40 studies. Removing any one of those studies leaves the all-edit retention rate between 24% and 28%. The corresponding 90% interval ranges from 53.33% to 66.67% over study omission, using a much smaller starting cohort. These ranges describe sensitivity to the registered study mix. The repo's simulated families and protocols do not provide a random sample of deployment environments. [Counts, failure categories and study-omission checks](wide_transfer/protected-law-retention.csv)
