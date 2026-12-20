# Learning and checking a complete decision from terminal returns

This engineering comparison uses one reserved draw, `2341399`, in the disclosed native Cribbage action law. Each receipt records the 12 packet and complete-program identities and one bounded terminal payoff. The individual lot payoffs and grades are latent. The simulator supplies the current packet and command coordinates, uniform packet sampling, and independent grades between 0.985 and 1. All gains use the expected grading of the exact packetwise oracle as the denominator. The result measures discovery and identification in this fixed law. Live admission, remap detection and operating harm use separate evidence. [Disclosed live comparison](WIDE_TRANSFER_LIVE_COMPLETE_PROGRAM_ARCHIVE_RESULTS.md)

The candidate search uses a regularized additive model with shared program effects, packet effects, and packet-by-program effects. The two fits share the first 64 uniform receipts. One continues logging uniformly. The other draws 16 posterior policy assignments at a time and executes each assignment on an independently reset receipt. At each checkpoint the fitted means select one full program per packet. The next 64 receipts either execute that fixed decision or collect uniform programs on the same packet streams. Each audit starts with fresh draws relative to its candidate fit. [Executable comparison](wide_transfer/pooled_program_credit.py)

Let $A$ contain the unweighted packet-by-program frequencies in each receipt. Let $y$ be the observed terminal payoff, and let $v$ give the selected policy's mass on each complete program. Given a bounded additive lot-payoff law, every compatible payoff vector $f$ obeys

$$
0\leq f\leq1,\qquad y\leq Af\leq y/0.985.
$$

Minimize $v^\top f$ over this set and independently verify the optimizer's dual bound. The extrapolation budget $\max(0,\widehat J-\min_f v^\top f)$ addresses this policy's decision direction. It allows any bounded table within the declared terminal-payoff law, including tables the predictor will fit poorly. Infeasible constraints flag a failed payoff law or an invalid receipt. An interaction outside the additive law can still leave the constraints feasible. The last column uses the same 64 targeted terminal returns with a one-sided Hoeffding bound and a simultaneous 5% error allowance across the eight candidates. This bound uses independent protected resets, bounded returns and the same known grading scale.

| Fit logging | Fit receipts | Total charged interactions | Predicted gain | Exact candidate gain | Fit-compatible lower | With uniform review | With targeted review | Direct targeted lower |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform | 96 | 21,440 | 73.42% | 67.18% | 10.61% | 10.61% | 52.80% | 47.69% |
| Posterior | 96 | 21,440 | 75.93% | 66.06% | 8.35% | 8.35% | 52.89% | 47.16% |
| Uniform | 192 | 34,304 | 72.50% | 75.59% | 33.64% | 33.64% | 60.86% | 54.78% |
| Posterior | 192 | 34,304 | 74.65% | 71.04% | 19.98% | 19.98% | 58.61% | 52.38% |
| Uniform | 384 | 60,032 | 74.96% | 80.33% | 28.19% | 28.19% | 69.61% | 60.47% |
| Posterior | 384 | 60,032 | 75.09% | 81.24% | 25.99% | 25.99% | 71.63% | 62.07% |
| Uniform | 768 | 111,488 | 78.70% | 90.30% | 42.47% | 45.50% | 80.65% | 69.89% |
| Posterior | 768 | 111,488 | 79.72% | 91.62% | 44.96% | 47.35% | 82.94% | 70.26% |

At 384 fitting receipts both candidate gains exceeded 80%, while the stronger compatible lower bound was 71.63% after review. At 768 fitting receipts a targeted audit tightened the lower bound by 35.15 to 35.58 points compared with the same number of uniform reviews. The posterior fit hurt exact gain at the first two clocks and raised it by 1.32 points at the last. Its final exact gain exceeded 90% and its targeted compatible lower bound cleared 80%. The earliest such certificate in this assay charged 111,488 interactions. The live archive study's early clock falls 8,192–16,384 interactions after a change. All sixteen assay rows reproduced byte for byte with SHA-256 `d424397e91f150e9b8ab48a905ea4c2fbac7473a61ad135e095e26ab36a11751`. [Reproduced rows](wide_transfer/pooled-program-credit-engineering.csv) · [Live assessment protocol](WIDE_TRANSFER_LIVE_COMPLETE_PROGRAM_ARCHIVE.md)
