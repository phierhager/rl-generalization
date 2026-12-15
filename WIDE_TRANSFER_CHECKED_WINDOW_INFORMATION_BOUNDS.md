# Bound what a shorter history can decide in two registered tasks

These calculations arise from the registered task laws, independently of the learner's run. They grant noiseless observations and a known objective within each stated information restriction. The bounds describe the best possible decision with that information. [Task registration](WIDE_TRANSFER_COHERENT_WINDOW_EXTERNAL.md) · [Exact calculations](wide_transfer/checked_window_information_bounds.py) · [Results](wide_transfer/checked-window-information-bounds.csv)

## Phase slips

The initial phase is uniform over three values. The next two phases each advance or retreat by one with equal probability. There are twelve equally likely ordered histories. For each proposed summary, group the histories yielding the same summary, count the most common correct commitment in each group and sum those counts. A decision rule can do no better even with perfect knowledge of the reporting law. Conditioning on report timing adds no information about the slip order because the phase lengths are drawn independently.

| Noiseless information retained | Stationary gain ceiling | Changed-objective gain ceiling |
| --- | ---: | ---: |
| Final phase | 50% | 50% |
| Last two phases | 50% | 75% |
| First and final phase | 75% | 75% |
| Multiset of the three phase values | 75% | 75% |
| All three values in order | 100% | 100% |

The same order of events can make a recent observation useful for one objective and insufficient for another. The exact ceiling applies to a controller whose commitment uses only the indicated summary and independent randomness, including the absence of a memory of earlier information in its own action sequence.

## Irreversible rank selection

Each batch contains four different values drawn from seven possibilities, presented in random order. The controller knows the required rank and retains every seen offer. With the preview hidden, all remaining subsets consistent with the observed offers have equal probability. At each decision, compute the success probability of accepting the current value and the expected value of waiting for another. Backward induction gives the optimal stopping decision in this finite problem.

The optimal success probability without previews is 75.00% for either extreme rank and 59.29% for either interior rank. With independent batches and six commitments, the maximum raw gain for mean batch success $p$ is $0.84p^6+0.16p$. The amplification survives seeing part of the preview. For a uniform subset of the four future values, the dynamic program weights unrevealed offers by the number of compatible multisets containing them.

| Exact preview values retained | Mean optimal batch success | Maximum raw gain |
| ---: | ---: | ---: |
| 0 | 67.14% | 18.44% |
| 1 | 72.01% | 23.23% |
| 2 | 78.16% | 31.66% |
| 3 | 87.02% | 50.41% |
| 4 | 100.00% | 100.00% |

There is a smaller sufficient representation when a controller encodes the full preview before the offers arrive. If the requested rank and objective are fixed, the target can take four values and needs two bits to reconstruct. If the rank is fixed and either objective can be selected after encoding, ten distinct target pairs require four bits. If any rank can be requested later, all 35 sorted previews must remain distinguishable and six fixed bits suffice. These are exact fixed-length memory requirements for reconstructing the requested target before observing the offers. They explain why an objective-specific compression can work under a stable goal and lose the information needed after a change. [Exact per-rank and memory results](wide_transfer/checked-window-information-bounds.csv)
