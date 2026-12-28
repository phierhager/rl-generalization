# How many queries identify an exclusive latent choice?

Grant the learner a checked reply polarity and a known conditional error rate. Exactly one of $k$ latent classes matches. Each query tests one class and gives an independently flipped binary reply. Start with a uniform prior over classes. In this model the posterior weight of class $i$ is proportional to the likelihood ratio of its positive and negative query counts. A query changes that class's weight and leaves the other likelihood weights intact. [Identifying reply polarity](OFFLINE_EXCLUSIVE_REPLY_IDENTIFICATION.md)

Solve a finite-horizon dynamic program with 15 informative queries per decision. At each step the learner can commit to the most likely class or query one class. Use a per-query price to trace the expected cost frontier and mix the policies that bracket the target. The fixed comparison optimizes over all prespecified allocations, including mixtures. The nonrepeating comparison can adapt its queries and cannot query the same class on consecutive steps.

For six independent decision windows, meeting 90% terminal accuracy requires 98.26% correct commitments per window. The table counts the expected queries across all six windows. It also gives the best attainable terminal accuracy with the full adaptive allowance, whether or not the target is reachable.

| Classes | Error per query | Fixed allocation | Adaptive | Adaptive, no consecutive repeats | Maximum terminal accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 2.5% | 23.35 | 13.54 | 14.56 | >99.99% |
| 3 | 10% | 47.18 | 21.42 | 23.43 | 99.70% |
| 3 | 20% | Unreachable | Unreachable | Unreachable | 88.44% |
| 4 | 2.5% | 35.32 | 17.70 | 19.53 | >99.99% |
| 4 | 10% | 72.56 | 28.17 | 31.96 | 98.60% |
| 4 | 20% | Unreachable | Unreachable | Unreachable | 75.38% |

At a 2.5% error rate, avoiding repeats adds 1.03 expected queries across the six three-class decisions. The nonrepeating policy still saves 8.79 expected queries against the best fixed allocation. At a 20% error rate, the cap itself prevents the 90% target even with optimal adaptive choices. These counts price informative queries under the specified response model. They leave the cost of learning that model, the independent release audit, and the total interaction time in fixed-length episodes outside the calculation. [Exact dynamic program](wide_transfer/exclusive_reply_query_budget.py) · [Full results](wide_transfer/exclusive-reply-query-budget.csv)
