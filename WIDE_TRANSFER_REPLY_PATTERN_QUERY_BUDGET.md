# How many protected commitment queries support a joint reply table?

Use the existing reply survey and fit the same full-pattern decision table after 8, 16, 24, 32, or 48 protected commitment trials. Compare independent uniform actions with a shuffled block that balances actions separately for each observed reply pattern within each fitting fold. Each policy is screened on eight separate outcomes and assessed on 32 matched independent resets. Study the prefixes and selection charges of both fitting streams over fresh draws in four disclosed families. [Implementation](wide_transfer/reply_pattern_query_budget.py) · [Matched outcomes](wide_transfer/reply-pattern-query-budget.csv)

| Fitting resets | Concurrent faults, independent | Concurrent faults, balanced | Channel diagnosis, independent | Channel diagnosis, balanced |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 52.69% | 61.82% | 74.09% | 77.02% |
| 16 | 84.18% | 86.86% | 95.93% | 95.89% |
| 24 | 91.78% | 92.44% | 99.80% | 96.04% |
| 32 | 100.00% | 96.28% | 99.80% | 99.80% |
| 48 | 100.00% | 100.00% | 99.80% | 99.80% |

With independent assignments, concurrent faults achieved 100% in all five laws at 32 resets. At 24 resets its weakest law attained 84.30%. Thirty-two independent resets cut the concurrent-fault fitting and screening charge from 8,880 to 7,104 interactions including sensing. Balancing by reply helped at the smallest budget and gave no consistent benefit at the larger ones. Grouping and stack routing remained at or below 12.50% for all compared settings.

At 16 independent resets, all 40 concurrent-fault candidates passed the positive-return screen, but the two fitting folds agreed on none of their full command tables. At 32 resets the tables agreed on 14 of 40 and independent return attained the ceiling in all 40. The sample budget needed to identify the same complete table in each fold is larger than the budget that produced a good policy here. Independent outcome assessment is still needed because a positive screening return can coexist with poor decisions on some histories. All 1,600 rows reproduced byte for byte on draws 2245600–2245607. [Live recovery clock comparison](WIDE_TRANSFER_REPLY_PATTERN_LIVE_DEVELOPMENT.md)
