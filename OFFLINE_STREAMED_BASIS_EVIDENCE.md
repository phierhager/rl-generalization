# Which protected episodes identify the basis objective?

The held-out streamed basis task issued no proposals. The payoff requires four independent catalogues to be solved exactly, with one irreversible accept or reject decision per row. Minimizing and maximizing versions provide the same row previews and accept the same commands. They can give different terminal outcomes for the same selected sets. This analysis supplies the public row decoder and commitment semantics to isolate the cost of discovering which weight objective applies. [Held-out result](WIDE_TRANSFER_CHECKED_PROGRAM_EXTERNAL_RESULTS.md) · [Task and payoff](wide_transfer/public_program_external_tasks.py)

We enumerated the feasible subsets and tied optima in each of 16,384 generated catalogues. An independent sample of the same size checked the estimates. The rank-four law uses the displayed binary vectors. The rank-three law projects away a bit. With independent catalogues and a fixed proposal rule, let $p_-$, $p_+$ and $p_\cap$ be the one-catalogue probabilities of satisfying the minimum objective, maximum objective and both. The probability of a distinguishing terminal outcome in a four-catalogue episode is $p_-^4+p_+^4-2p_\cap^4$. [Enumeration and episode analysis](wide_transfer/offline_streamed_basis_evidence.py)

| Proposal rule | Rank four distinguishing probability | Rank three distinguishing probability | Episodes for 95% detection, rank four / rank three |
| --- | ---: | ---: | ---: |
| Uniform binary commitments | $1.01\times10^{-8}$ | $6.00\times10^{-9}$ | About 297 million / 499 million |
| Uniform subsets of the correct size | $1.81\times10^{-6}$ | $2.62\times10^{-6}$ | About 1.66 million / 1.14 million |
| Uniform independent subsets of the correct size | 0.00589% | 0.05170% | 50,865 / 5,794 |
| Cheapest rows of the correct count | 4.19% | 0.82% | 70 / 365 |
| Minimum-weight independent basis | Approximately 100% | Approximately 100% | 1 / 1 |

The independent sample reproduced the ordering. It estimated 70 and 372 episodes for the cheapest-rank-sized probe. Complete table replay reproduced the primary estimates byte for byte. At 212 full episodes, the protected fit budget would yield only 0.0125 expected objective-distinguishing outcomes under the rank-four uniform independent-subset logger. The cheapest-subset probe raises that expectation to 8.88, while the joint rank-and-weight witness distinguishes the two objectives on essentially every episode. These last probes require the specified structural access. A learner must separately identify or falsify that access before treating the information rates as available. [Primary estimates](wide_transfer/offline-streamed-basis-evidence.csv) · [Independent catalogues](wide_transfer/offline-streamed-basis-evidence-independent.csv)
