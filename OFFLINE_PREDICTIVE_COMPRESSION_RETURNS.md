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
