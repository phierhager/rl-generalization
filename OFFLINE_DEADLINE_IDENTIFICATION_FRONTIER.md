# Protected evidence rate limits reliable decisions before a deadline

Suppose a candidate provides a unit gain per operating interaction in a favorable world. In each adverse world it causes harm on its first deployment. Before deciding whether to deploy, a learner can run protected queries whose outcomes arrive only after a known interaction cost. Let the favorable output distribution for query $a$ be $P_a$, the adverse output distribution in world $j$ be $Q_{ja}$, and the cost be $c_a$. Queries may depend on all evidence to date. Baseline and protected-query time earn zero incremental gain. Let the probability of ever deploying in each adverse world be at most $\delta$.

Define a protected information rate by the linear program

$$
\rho=\max_{x_a\ge 0,\;\sum_a c_a x_a\le 1}\min_j\sum_a x_a D_{\mathrm{KL}}(P_a\|Q_{ja}).
$$

If $q_t$ is the favorable probability of deployment by time $t$, stop the history at deployment or time $t$. For every adverse world, the KL chain rule and data processing through the deployment indicator give

$$
\operatorname{kl}(q_t,\delta)
\ \le\ \sum_a \mathbb E_P[N_a(t)]D_{\mathrm{KL}}(P_a\|Q_{ja})\quad\text{when }q_t\ge\delta.
$$

The expected protected costs sum to at most $t$. Taking the least informative adverse world bounds the right side by $t\rho$. Thus $q_t$ is at most the largest $q\in[\delta,1]$ satisfying $\operatorname{kl}(q,\delta)\le t\rho$. Averaging these upper bounds over $t=0,\ldots,T-1$ bounds cumulative oracle-normalized gain by deadline $T$. The statement applies to adaptive query selection and early stopping. An exactly indistinguishable adverse world makes $\rho=0$ and bounds the favorable gain by $\delta$ at every deadline. An expensive but distinguishable world can keep the bound low even when a certificate eventually releases reliably.

The bound uses per-world unconditional harm probability. In this setup an adverse deployment always causes harm, so its conditional harm given deployment is one. If every protected outcome has positive probability in both worlds, every finite pre-deployment history that permits release in the favorable world also has positive probability in the adverse world. Enforcing a 5% conditional harm limit in the adverse world then rules out favorable deployment at every finite deadline. The information rate characterizes the time cost of a particular falsification problem. Its scope depends on the adverse worlds and the reliability of the query distributions. [Earlier protected probe tests](OFFLINE_ROBUST_DECISION_PROBE_SELECTION.md)

## Numerical test

Use protected Bernoulli outcomes with $P_a=\operatorname{Bernoulli}(1/2)$ and three adverse distributions. Use four query costs and four fixtures with one shared probe, complementary evidence, a weakly distinguishable alternative, or an exact alias. Compare uniform query assignment, the best fixed information-rate allocation, and an allocation that recomputes the rate for the adverse worlds still compatible with the evidence. Test each adverse world with an anytime likelihood ratio at level 5%. Release only when all three adverse worlds have been rejected. Use 8,192 independent replications per favorable and adverse law and score horizons 512, 2,048 and 8,192 interactions. Compare measured cumulative gain against the information-rate upper bound and record empirical adverse release at the same clocks. [Implementation](wide_transfer/deadline_identification_frontier.py)

| Fixture and deadline | Uniform gain | Fixed information-rate gain | Reallocated gain | Theoretical upper bound |
| --- | ---: | ---: | ---: | ---: |
| Shared query, 2,048 | 39.62% | 87.70% | 87.70% | 96.17% |
| Complementary queries, 2,048 | 40.25% | 47.12% | 66.18% | 90.19% |
| Complementary queries, 8,192 | 83.54% | 86.03% | 91.52% | 97.55% |
| Weak alternative, 8,192 | 8.17% | 6.27% | 25.00% | 64.33% |
| Exact alias, 8,192 | 0.00% | 0.00% | 0.00% | 5.00% |

The largest empirical adverse release rate was 3.99%. In the complementary fixture, focusing on the remaining plausible adverse worlds earned more time for operation after ruling out the easier alternatives. In the weak fixture even the information-rate upper bound rules out 80% cumulative gain by the last deadline. Both information-rate methods abstained immediately in the exact alias. All 144 output rows reproduced byte for byte, with SHA-256 `4c4d51067efb5660e509b8b39a5ae6b8226b176745e2997c68db1fc0b078e4b9`. [Complete fixture table](wide_transfer/deadline-identification-frontier.csv)
