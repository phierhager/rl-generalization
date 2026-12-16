# Predictive compression can erase a payoff-relevant distinction

The registered irregular motif mechanism illustrates an identification limit using the stated simulator law. A latent uniform tag $x$ emits the three reports $x,x+1,x+2$ modulo three before a commitment. Emission times and unrelated distractors are independent of the tag. In the neutral law the commands leave these readings unchanged. The calculation uses the known transition and payoff rules and makes no use of scientific outcomes. [Registered mechanism](WIDE_TRANSFER_LIVE_REPORT_GROUP_EXTERNAL.md)

The multiset of reports seen so far is sufficient to predict the remaining public report symbols. The first report determines the next, two distinct reports determine the missing third, and three reports are always followed by the same commitment symbol. The next window's tag is independent. The multiset of the completed motif is identical for all three possible tags. At the decision, a representation that retains only that multiset carries zero bits about the tag, compared with $\log_2 3$ bits for the ordered motif.

Each episode pays for at least seven correct commitments in eight windows. If the completed count is the only retained tag-dependent information at commitment, selecting among the three productive commands succeeds with probability $1/3$ per window. Under the same-information ordered representation and the known tag-to-command map, every commitment is correct. A uniform command among all four choices succeeds with probability $1/4$. All values below use the registered mean payout weight of 0.987 per correct commitment.

| Policy information | Chance of an above-reference episode | Mean fraction of the return envelope |
| --- | ---: | ---: |
| Ordered motif and known binding | 100% | 98.70% |
| Completed counts only | 0.259% | 0.226% |
| Uniform commands at commitment | 0.038% | 0.033% |

An abstraction can predict the public stream correctly through every report while merging histories that require different decisions at commitment. A checked action-response or transition model needs payoff evidence in the directions the compression discards. For this example, a single ordered binding governs all eight commitments and a coherent trial can supply evidence about the whole binding. This relies on an available intervention that reaches the payoff and an independent check of any policy proposed from it. [Exact finite calculation](wide_transfer/offline-order-motif-information.csv)

## How much an ordered representation can reveal within the query budget

Suppose the order representation and commitment markers are already known, while the binding from three tags to four commands is any of the 24 injective assignments. Sample distinct complete assignments uniformly for protected trials. Each observed tag sequence and terminal return constrains the binding. Seven correct commitments and eight correct commitments have disjoint payout intervals in this mechanism, so the record distinguishes zero, seven and eight correct commitments.

| Distinct protected trials | Chance of any positive payoff | Mean bindings still compatible | Probability of a unique binding, bounded |
| --- | ---: | ---: | ---: |
| 8 | 46.52% | 7.48 | 0%–66.41% |
| 16 | 78.86% | 1.98 | 2.47%–93.50% |
| 20 | 90.66% | 1.18 | 82.37%–98.43% |
| 24 | 100% | 1.002 | 99.81%–99.94% |

For each incorrect binding, the calculation counts tag sequences under which it and the truth give the same terminal outcome. Averaging its survival over the distinct query bank gives its marginal probability of remaining compatible. The sum gives the expected number of surviving alternatives and a union bound on a remaining ambiguity. The largest marginal survival gives the other bound.

Within this bank, any incorrect complete assignment earns at most 17.56% of the oracle improvement. If two bindings remain plausible, even a mixture over the bank can guarantee at most 58.78% across those two worlds. Finding positive payoff and establishing a near-oracle decision are distinct milestones. These calculations assume exact order and marker recovery, a stable injective binding, and independent protected resets. [Exact bank forecast](wide_transfer/offline-order-motif-bank-forecast.csv)

For a second comparison, give the 24 bindings equal prior probability and use the same fixed ordering of possible trials. One rule follows that ordering. The adaptive rule skips any binding that earlier reports already contradicted. Both require a unique remaining binding and at least one positive payoff. Exact propagation over the observable tag counts and the three terminal payoff categories gives the following results.

| Protected trials | Fixed order | Skip contradicted bindings |
| --- | ---: | ---: |
| 8 | 38.77% | 46.98% |
| 12 | 54.71% | 68.85% |
| 16 | 72.15% | 88.76% |
| 20 | 86.70% | 99.56% |

Skipping ruled-out trials raised the probability of reaching a unique, payoff-supported binding by 16.60 points at 16 resets. Requiring a positive outcome prevents an all-zero outside-class process from producing a confident release through elimination alone. The calculation concerns discovery within the ordered motif class. Live admission still requires independent gain and pressure checks. [Adaptive and fixed calculations](wide_transfer/offline-order-motif-adaptive-forecast.csv)
