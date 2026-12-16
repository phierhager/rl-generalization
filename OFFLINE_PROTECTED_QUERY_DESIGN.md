# Design probes for the decision that follows the evidence

In the disclosed binary latch construction, 12 possible laws differ in the productive command pair, the target parity sign and which command toggles the latch. Grant exact public parity and all 12 update hypotheses. The learner observes terminal feedback from a protected nine-commitment program. This calculation allows a probe to choose any of the three commands or idle after seeing the current parity. The probes and final controller can adapt to all prior outcomes. [Latch construction](OFFLINE_SYNDROME_LATCH_BOUND.md) · [Fixed-bank discovery bounds](OFFLINE_ACTION_MEMORY_QUERY_BUDGET.md)

During a probe, propagate the latch and mistake count of every possible law along the executed path. At the end, each law predicts one of three outcomes, namely no payout, a payout with eight correct commitments or a payout with all nine correct. Those three payoff ranges are disjoint under the declared grade weights. Maintain the set of laws that predicted the observed outcome. A dynamic program values each proposed action by how much gain the resulting evidence supports in later decisions. Compute separate optima for seeing any positive query, for the final policy's expected gain, and for identifying a unique law. The binary feedback comparator pools the two positive categories. [Exact dynamic program](wide_transfer/offline_protected_query_design.py)

| Protected queries | Best probability of positive discovery | Best final gain, graded feedback | Best probability of identifying a unique law, graded feedback |
| ---: | ---: | ---: | ---: |
| 6 | 57.31% | 65.32% | 56.46% |
| 7 | 66.52% | 74.52% | 65.83% |
| 8 | 75.53% | 83.51% | 75.38% |
| 9 | 84.28% | 91.78% | 85.75% |
| 10 | 92.25% | 97.77% | 95.44% |

The 83.51% figure exceeds the 76.88% gain upper bound for eight queries confined to the static and alternating complete-policy bank under the same noiseless reports. A rule that requires a positive fitting outcome before nominating a policy has at most 75.53% availability at that budget, even with unrestricted probes. Negative outcomes can remove candidate update laws and improve the final decision. Binary returns retain most of this advantage, with an eight-query optimum of 83.44% final gain. Command relabeling and parity inversion act transitively on the 12 laws and preserve the reset distribution. Randomly applying those transformations to an optimizing strategy equalizes its expected gain across the declared laws.

The same calculation gives an upper bound of 52.20% worst-law gain whenever at least two update laws remain compatible. For each pair, the optimum under an equal mixture upper-bounds the smaller gain, and 52.20% is the largest such pair bound. An individual certificate for 80% gain therefore requires a unique law in this example. That certificate is available on at most 75.38% of draws at eight queries, 85.75% at nine and 95.44% at ten with graded feedback. This separates high expected performance from the ability to certify equally high gain before committing.

The result assumes the declared finite update family and exact parity. A law outside that family needs separate evidence about its effects and protection. An independent enumeration of all two-step policies reproduced the zero-query gain and single-query discovery optima at that horizon. [Exact values and replay targets](wide_transfer/offline-protected-query-design.csv)
