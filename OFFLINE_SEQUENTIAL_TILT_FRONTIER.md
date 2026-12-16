# Repeat supported policy certificates within one experience budget

Allocate the same number of complete trajectories to one, four or eight sequential certificates. Begin from the same logging policy. After each positive local certificate, sample the next block under the newly certified policy in the simulator. Allocate the 5% confidence budget across all updates and reuse earlier upper bounds on the harm of the current policy while the law is fixed. The one-step arm uses a fixed log. The sequential arms collect fresh simulated episodes under each accepted policy. [Sequential experiment](wide_transfer/offline_sequential_tilt_frontier.py) · [One-step certificate](OFFLINE_DIRECTIONAL_TILT_CERTIFICATE.md)

For a centered trajectory score $S$ with a known variance proxy $M$, Hoeffding's lemma gives $\Pr(|S|\ge x)\le 2\exp[-x^2/(2M)]$. A bounded payoff or harm indicator $Y$ with a certified mean upper bound $q$ then satisfies $\mathbb E[Y^2 S^2]\le \min\{M,2Mq(1+\log(2/q))\}$. Split at $S^2=2M\log(2/q)$ and integrate the remaining tail to obtain the bound. The localized variant spends an extra confidence allocation on the payoff mean. Its upper bound on the baseline harm probability also localizes the variance of the directional harm score.

| Fixture, 32,768 logging episodes | One standard step | Eight standard steps | Eight localized steps |
| --- | ---: | ---: | ---: |
| Graded return, two scored decisions | 19.44% | 74.88% | 77.22% |
| Sparse return, two scored decisions | 9.68% | 65.76% | 68.23% |
| Graded return, eight scored decisions | 5.40% | 32.35% | 31.81% |
| Graded return, sixteen scored decisions | 2.56% | 10.69% | 10.29% |
| Sparse return, eight or sixteen scored decisions | 0% | 0% | 0% |

Entries are the fractions of the exact oracle improvement under a 5% population harm constraint. Across the engineering cases, no simulated history exceeded 5% true harm at an accepted step. At the smaller 8,192-episode budget, four standard steps earned 11.46% in the graded eight-decision problem, compared with 6.34% with eight steps. Additional revalidation can expand the frontier, while short fitting blocks and sparse returns can exhaust the evidence needed to certify a step. All 72 rows reproduced byte for byte with SHA-256 `7ca0059e81a52f22743db57c9ecdedeebe8a5c0cdbe52aa334e7ad351ae9f148`. [Matched simulation records](wide_transfer/offline-sequential-tilt-frontier.csv)
