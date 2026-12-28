# Learn the decision and audit a repeated fault from offline paths

Use five-commitment paths in the disclosed concurrent-fault dynamics. Give the learner an aligned public reply category, the controlled transition law, and a bank of 81 possible bindings from four categories to three repair commands. An offline episode logs its categories, chosen commands, and one terminal observation. The graded case reveals the number of correct commitments. The sparse case reveals only whether every commitment was correct. Compare uniform commands sampled independently at each decision with a random complete category-to-command mapping sampled once per episode. [Disclosed dynamics and response classes](OFFLINE_CONCURRENT_REPLY_FRONTIER.md)

Keep every binding compatible with the complete logged terminal outcomes. Execute a command only where all surviving bindings agree, and use the reference otherwise. The adverse class can instead incur a raw loss after three consecutive equal-state repairs with the same command. That class predicts identical paths before the triggering conjunction. A clean logged trajectory through the conjunction excludes it in this deterministic comparison. While the adverse law remains compatible, test restricted versions of the consensus policy and retain the one providing the highest lower gain with at most 5% harm. The transition law gives their exact probabilities of reaching the conjunction. [Policy and risk calculation](wide_transfer/offline_concurrent_binding_development.py)

| Terminal feedback | Offline paths | Independent commands, conservative gain | Episode mappings, conservative gain |
| --- | ---: | ---: | ---: |
| Graded count | 8 | 48.93% | 76.58% |
| Graded count | 16 | 60.79% | 92.57% |
| Graded count | 32 | 76.68% | 98.97% |
| Graded count | 64 | 90.26% | 100.00% |
| Completion only | 32 | 8.16% | 73.85% |
| Completion only | 64 | 17.61% | 96.92% |
| Completion only | 128 | 29.72% | 99.79% |

With 16 graded paths, both loggers identified the full nominal binding on every draw. The adverse law still matched 59.77% of the independent-command logs and 11.33% of the episode-mapping logs. The nominal consensus policy in those unresolved cases exceeded the 5% harm constraint in the compatible adverse law. The robust policy's conservative gain with episode mappings reached 92.57%, and 32.81% of those chosen policies lacked a complete matching trajectory anywhere in their logs. Coverage of the triggering conjunction and the consistency of the terminal evidence distinguish these settings. [All log sizes and coverage outcomes](wide_transfer/offline-concurrent-binding-summary.csv)

The loss rule, public categories and transition law are supplied assumptions in this disclosed model. The bounds hold simultaneously across the surviving reward bindings and the declared stress alternative. The build used 256 fresh matched log cohorts and reproduced all 7,168 rows byte for byte. The raw CSV SHA-256 is `4786b40d5edfb7bd0445ef5d91af62156755437bc2412facfe9070e75d6f92a9`.
