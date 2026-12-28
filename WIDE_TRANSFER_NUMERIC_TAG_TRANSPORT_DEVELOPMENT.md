# Test small changes to a retained numeric decision rule

Fit a factored terminal-credit policy on 48 ordinary protected stationary episodes. After the edit, compare the archived policy and three cyclic reassignments of its observed group tags. Reassignment preserves the other numeric coordinates. Give each policy six fresh protected screening episodes and require a material improvement on both disjoint screen folds before switching. A fresh fit uses 24 ordinary protected episodes and the same numeric credit learner. Assess all policies on different protected resets. [Procedure](wide_transfer/numeric_tag_transport_development.py)

| Disclosed law | Archived policy | Screened transport | Fresh terminal fit |
| --- | ---: | ---: | ---: |
| Conveyor objective | 67.23% | 69.50% | 66.62% |
| Optical-trap objective | 33.01% | 39.90% | 36.79% |
| Fermenter objective | 55.64% | 61.21% | 61.77% |
| Buoyancy objective | 39.37% | 40.21% | 25.53% |
| Conveyor dynamics | 68.99% | 69.46% | 55.04% |
| Optical-trap dynamics | 58.33% | 60.16% | 48.75% |
| Fermenter dynamics | 67.24% | 71.93% | 56.05% |
| Buoyancy dynamics | 47.21% | 47.21% | 32.98% |

Retained tag transport changed the selected policy in 23 of 96 matched comparisons across three disclosed laws and four families. Independent assessments found 19 wins and four losses against the archive in those changed cases. The screen and fresh fit each reserve 24 new protected episodes. Buoyancy stayed below 41% of the oracle envelope after the objective edit in both repair arms. All assessment receipts met the protected raw return floor. The archived representation can help preserve early gain, while simple tag shifts leave meaningful objective adaptation unresolved. All 96 records reproduced byte for byte with SHA-256 `2c3586156109a01c7165cd4c1eddf3d9785a9e53e969bb41c99be8c517733354`. [Complete results](wide_transfer/numeric-tag-transport-development.csv)
