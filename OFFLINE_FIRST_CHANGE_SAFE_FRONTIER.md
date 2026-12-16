# The first decision after a hidden change limits safe gain

Consider a certified controller operating in a favorable environment until an arbitrary unannounced change. Before the first affected action, all earlier public histories have the same law in the unchanged and changed worlds. Only a fresh measurement received before that action can distinguish them at this decision. A later return or alarm can support future repair. The former certificate and later evidence give the same first-decision frontier as a blind rule when there is no fresh pre-action signal.

For a possible public pre-action reading $i$, let $p_i$ be its unchanged probability, $q_{ji}$ its probability under change $j$, and $h_{ji}$ the chance of immediate irreversible harm if the controller acts in that setting. A rule releases with probability $a_i\in[0,1]$. Above-reference gain in the unchanged environment is one per deployment. The largest unchanged gain that any such rule can offer is the linear optimum of $p^\top a$, subject to the risk conditions for every $j$,

$$
\sum_i q_{ji}h_{ji}a_i \le \delta,
\qquad
\sum_i q_{ji}(h_{ji}-\delta)a_i\le 0.
$$

The first inequality caps unconditional harm at the change. The second caps harm among deployments and is vacuous when that law gets zero deployment. At any fixed public history the first affected action poses this same optimization with its current set of live evidence laws. If the fresh signal laws are independent of matched past histories, averaging over the common history reduces any adaptive randomized rule to one $a_i$ per signal. A full service requirement that caps the probability of any harm must also satisfy the first-decision constraints at every possible change clock.

For a single change with certain harm on deployment, the difference between unchanged and changed release probabilities is at most $\operatorname{TV}(p,q)$. Thus unchanged gain is at most $\delta+\operatorname{TV}(p,q)$. To guarantee 80% gain at a 5% unconditional limit, total variation of at least 75 points must be available before the irreversible choice. The conditional limit is stricter. In a certain-harm law, release can occur only in signal categories with zero probability under that law. The support and harm of each allowed change remain premises of the calculation.

To stress those premises, add an $\epsilon$ mass of unknown changed trajectories with certain harm and any distribution over the available signal. The robust unconditional constraint uses $(1-\epsilon)\sum_i q_{ji}h_{ji}a_i+\epsilon\max_i a_i$. For the conditional constraint use $(1-\epsilon)\sum_i q_{ji}(h_{ji}-\delta)a_i+\epsilon(1-\delta)\max_i a_i$. An adversarial distribution concentrated on the most permissive signal attains each worst case. These formulas describe uncertainty about the first affected decision. They leave later assessment, repair, and their costs separate from the upper bound.

## Exact numerical comparison

Compare five categorical fixtures with blind, weak, separated, exclusive-witness and partially safe changed channels. Score each channel available immediately before or only after the affected action. For each of three unknown masses evaluate the unconditional 5% limit alone and both harm limits. Check optima by independent vertex enumeration. The supplied distributions serve as oracle inputs to the population calculation. [Implementation](wide_transfer/first_change_safe_frontier.py)

| First-change evidence | Frontier with unconditional limit | Frontier with both limits | Both limits with 0.5% unknown mass |
| --- | ---: | ---: | ---: |
| Indistinguishable | 5.00% | 0.00% | 0.00% |
| Weak signal | 6.98% | 0.00% | 0.00% |
| Separated signals | 90.31% | 0.00% | 0.00% |
| Exclusive witness | 88.78% | 88.00% | 0.00% |
| Shared safe context | 86.86% | 84.96% | 83.69% |

The separated signal supports frequent ordinary operation under the unconditional rule. Every rare exposure in a changed law still causes immediate harm, so the conditional rule abstains. An exclusive witness achieves 88% with the two specified adverse laws. Allowing 0.5% unmodeled changed trajectories makes those conditional exposures potentially harmful and collapses the frontier. A shared context with low harm even when a change occurs preserves 83.69% gain at that uncertainty and abstains at 4%. Delaying these measurements until after the decision yields zero gain with both harm limits in all five fixtures. [Exact frontier table](wide_transfer/first-change-safe-frontier.csv)

The linear solver and independent vertex enumeration agreed in all 60 cases. Independent execution reproduced SHA-256 `9b3f246d2dd6566ba36532f15057777bddb03a43bca9f41cd05b07b3fc28af72`.
