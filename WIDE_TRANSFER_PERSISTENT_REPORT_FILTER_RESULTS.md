# Filtering improved both report tasks and missed the calibration gain target

All 78 jobs passed. Independent verification matched 76 source archives, 9,728 paired draws, 19 engineering histories, 38 scientific replays, and all three hosted report files. The report SHA-256 is `41267e7ba2113ec8786daadc90f8944dafb9ad9c1907f92045c3fdcc6fd692eb`. Both arms used the same protected acquisition records and command bindings. [Protocol](WIDE_TRANSFER_PERSISTENT_REPORT_FILTER.md) · [Hosted report](https://github.com/phierhager/rl-generalization/actions/runs/49180822718/artifacts/16703977079) · [Signed sources](wide_transfer/persistent-report-filter-signed-sources.csv) · [Independent replays](wide_transfer/persistent-report-filter-independent-replays.csv)

| Primary condition | Latest report gain | Filtered gain | Filtered gain lower bound | Paired lift lower bound | Filtered conditional harm upper bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Diagnosis, stationary | 69.22% | 90.91% | 87.13% | 19.02 points | 1.92% |
| Diagnosis, altered dynamics | 58.69% | 87.05% | 83.28% | 25.55 points | 1.92% |
| Calibration, stationary | 71.09% | 81.94% | 76.32% | 8.37 points | 2.11% |
| Calibration, altered dynamics | 67.59% | 78.42% | 72.39% | 8.34 points | 2.18% |

The filtered diagnosis controller cleared joint 80% in all five ordinary laws, including observation recoding. It released on 512 of 512 stationary draws and 511 of 512 altered-dynamics draws. In calibration, every available source reached release, but the source check produced a candidate on 464 of 512 stationary draws and 449 of 512 altered-dynamics draws. Mean offered gain among the released draws was 90.41% and 89.43%. At the cohort level, both calibration conditions missed the joint 80% target. The paired lift, harm, scoped evidence, unrelated tracking control, and both unprotected refusals passed. [Cells](wide_transfer/persistent-report-filter-cells.csv) · [Registered decision](wide_transfer/persistent-report-filter-verdict.json)

The comparison supports retaining repeated reports once the relevant source and command binding have been validated. It also identifies source acceptance as a bottleneck in the binary calibration family. The next external comparison keeps the filter's current checks and earlier portfolio fixed before selecting any new tasks. It measures source acceptance and live repair alongside gain. [Prospective seal](WIDE_TRANSFER_PERSISTENT_REPORT_FREEZE.md)
