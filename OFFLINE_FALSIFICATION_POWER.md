# When a successful structural check bounds decision harm

A probe can justify a more aggressive policy only to the extent that it would detect failures that can reverse that policy's gain. In the reply example, isolated requests supplied the same checked delay support in the preemptive mailbox and the serial queue. Adjacent requests exposed the queue's delay. The observation that all 12 protected checks pass has different implications depending on the probability that a genuinely harmful interaction would produce a detectable report. [Disclosed reply comparison](WIDE_TRANSFER_REPLY_OVERLAP_DEVELOPMENT.md)

Let (H) denote a counterfactual loss from a fixed candidate under the target reset law. Suppose a separately justified evidence model guarantees that a protected probe produces a contradiction with probability at least (s) whenever the candidate would incur this loss. Then the contradiction rate (q) is at least (sP(H)). If (U_q) is a one-sided binomial upper bound from independent probe episodes, the same confidence event gives (P(H)\leq\min(1,U_q/s)). Use a conservative lower bound on (s) when estimating power and account for its estimation error separately. Count episodes as the independent units when reports within an episode share a hidden queue.

| Minimum detection probability (s) | Upper harm bound after 12 contradiction-free episodes | Episodes needed for a 5% harm upper bound at 95% one-sided confidence |
| ---: | ---: | ---: |
| 100% | 22.09% | 59 |
| 90% | 24.55% | 66 |
| 50% | 44.18% | 119 |
| 25% | 88.37% | 239 |
| 0% | 100.00% | Unresolved |

For zero contradictions in (n) episodes, (U_q=1-\alpha^{1/n}) at one-sided tail probability \(\alpha\). At the registered \(5\times10^{-5}\) tail, the counts to reach the same 5% upper bound become 194 and 216 for guaranteed detection and 90% detection, respectively. A 12-episode adjacent-request screen can distinguish a substantial queue interaction and still require the independent exact-policy audit for operational release.

If a harmful world can suppress all the reports that would reveal it, the probe result has zero guaranteed detection power. Even a contradiction rate of 1% is compatible with either a 1% harm rate with guaranteed detection or harm in every case with 1% detection. More clean probe runs alone leave those mechanisms unresolved. The choice is to find a decision-relevant probe with measurable power, constrain the candidate to a behavior with an identifiable consequence, or abstain. [Exact calculations](wide_transfer/reply_falsification_bound.py) · [All sample sizes](wide_transfer/reply-falsification-bounds-dec14.csv)
