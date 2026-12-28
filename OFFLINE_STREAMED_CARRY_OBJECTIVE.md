# How much logged experience distinguishes opposite carry objectives?

In the disclosed streamed-arithmetic task, the same randomized digits induce the same carried state and public histories under the stationary and reversed objectives. The objectives require opposite commands at every write. Terminal reward is positive only when all twelve writes comply with the active objective. A randomized action sequence exposes the objective exactly when it would earn positive reward in either law. The protected ordinary floor is identical under both goals. [Task](wide_transfer/public_segment_count_external_tasks.py) · [Exact calculation](wide_transfer/streamed_carry_objective_information.py)

Let $q$ be the probability that the logger supplies such a distinguishing trajectory. Its one-log total variation between the two objective laws is exactly $q$. The two laws agree on the full data and payout whenever neither accepts the issued writes. With $n$ independent logs, the common probability is $(1-q)^n$. Even with both possible objectives supplied, the worst-law normalized gain is at most

$$
0.9925\left[1-\tfrac12(1-q)^n\right].
$$

The factor 0.9925 is the mean score of a successful episode relative to the analytical improvement ceiling. In the specified two-law problem the bound is achievable. After any distinguishing trajectory, use the whole-arithmetic policy for the identified objective. Conditional on the common histories, choose between the two complete policies with equal probability. Independent fresh episodes separate learning from that evaluation. [Exact calculation](wide_transfer/streamed_carry_objective_information.py)

| Logger for the 12-place task | Distinguishing probability per log | Worst-law gain after 48 logs | Logs needed for 80% | Logs needed for 90% |
| --- | ---: | ---: | ---: | ---: |
| Reference | 0 | 49.63% | Never | Never |
| Uniform legal commands | 0.00001192% | 49.63% | 7,943,875 | 14,091,781 |
| Nonrepeating legal commands | 0.00001192% | 49.63% | 7,944,368 | 14,092,656 |
| Uniform choice of the two writes at known write times | 0.04883% | 50.77% | 1,939 | 3,440 |
| Best choice from the current digits and place | 5.63135% | 96.18% | 17 | 29 |
| Whole-arithmetic probe under one putative goal | 100% | 99.25% | 1 | 1 |

The locally informed logger may use the two current digits and the place index. It receives the arithmetic family and the physical write commands. It cannot retain incoming carry. An exact dynamic program keeps nondominated completion counts for each incoming carry and objective. This optimizes the chance that either goal accepts the full sequence. A logger with offline access to the whole arithmetic procedure can instead test one objective directly. Sixteen independent matched whole-arithmetic probes had identical actions and observations across the two laws, with successful terminal reward in the nominated law and retreat in the other in every pair. Exhaustive enumeration independently verified the local program at three places. [Exact enumeration and source rates](wide_transfer/streamed-carry-objective-information.csv)

These sample requirements concern identification of the objective once the two possible laws and arithmetic procedure are given. The sealed count learner failed to find a certifiable arithmetic controller even with active protected exploration. Identifying the state update and querying the resulting objective are separate evidence requirements. [Held-out carry qualification](WIDE_TRANSFER_SEGMENT_COUNT_EXTERNAL_RESULTS.md)
