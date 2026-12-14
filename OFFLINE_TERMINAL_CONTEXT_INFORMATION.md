# Which offline logs resolve sparse context-dependent decisions?

The common-shock hedge issues twelve commitments based on two brief binary reports per commitment. Its single terminal payoff improves only when at least eleven commitments are correct. Knowing either report by itself leaves the desirable command equally likely to be either of the two alternatives. The held-out rooted learner supplied no policy in this family. This analysis isolates which logging distribution identifies the useful context-to-command map when the reports and two possible commitments are already identified. [Held-out comparison](WIDE_TRANSFER_ROOTED_ROLE_EXTERNAL_RESULTS.md) · [Hedge mechanism](wide_transfer/public_rooted_role_external_tasks.py)

Treat the report pair as one of four independent equiprobable contexts and consider all sixteen possible binary decision tables. One logger chooses each commitment independently and uniformly. The other draws one uniform decision table per episode and uses it at every occurrence of its contexts. Both loggers commit to each command with probability one half at every time and for every context. Their trajectories differ in how commitments repeat within an episode.

For each complete log, eliminate every table whose implied terminal outcome disagrees with the observation. Count compatible tables exactly by enumerating the contexts and decisions as multinomial count vectors. Use inclusion–exclusion over the remaining alternatives to compute the probability of unique identification after independently reset episodes. The calculation uses the same feedback threshold for every decision table. The final-payoff variation in the fixture is independent of the table conditional on success. [Exact computation](wide_transfer/offline_terminal_context_information.py) · [Identification probabilities](wide_transfer/offline-terminal-context-information.csv)

| Possible decision tables | Logger | Episodes for 80% identification | Episodes for 90% | Episodes for 95% |
| --- | --- | ---: | ---: | ---: |
| All 16 | Independent commitments | 533 | 703 | 852 |
| All 16 | One shared table per episode | 18 | 23 | 27 |
| Two opposing rules | Independent commitments | 253 | 362 | 471 |
| Two opposing rules | One shared table per episode | 7 | 10 | 13 |

The two opposing rules prescribe different commitments on every context. Their logs agree whenever the same action trajectory fails in both worlds. One episode has a distinguishing outcome with probability 0.635% under independent commitments and 20.657% when the logger samples a shared table. If a protected probe can execute either of the two known tables and observe its full outcome, a single episode distinguishes them in this fixture. That probe requires the candidate class and compatible intervention.

With two or more compatible tables, choose any surviving pair. It disagrees on at least one of the four contexts. If that context occurs at least three times, a single commitment sequence cannot meet the eleven-correct condition in both worlds. Before terminal feedback, the same controller sees the same history in those worlds. Even a randomized controller therefore has worst-world expected gain no greater than $(1+\Pr[\mathrm{Binomial}(12,1/4)\le2])/2$, or 69.53% of oracle gain. For the two opposing rules the bound is 50%. In this known class, an 80% guarantee conditional on the logged evidence requires identifying the decision table. Identical marginal support can correspond to very different identification costs.

## Choose the next protected experiment from the surviving tables

After every observed terminal outcome, choose a new whole-episode table from the sixteen possible probes. The contexts remain independent and unobserved before the table is selected. Given the surviving table set $S$ and recorded context counts $c$, each probe $g$ splits $S$ into models predicting a positive return and those predicting the reference return. These observations have deterministic membership for the specified model class. [Adaptive budget calculation](wide_transfer/protected_terminal_context_frontier.py)

Let $F_n(S)$ count successful model and context-sequence combinations after $n$ more probes, with $F_0(S)$ equal to one for a singleton and zero otherwise. Maximize the sum of the two continuation counts over probe tables at every state, weighted by the number of context sequences producing each count vector. Context permutations and independent swaps of each context’s two action names reduce all 65,536 candidate subsets to 402 equivalence classes. The probability is $F_n(S)/(|S|4^{12n})$. [Reproducible budget curves](wide_transfer/protected-terminal-context-frontier.csv)

| Target probability of unique identification | Uniform tables | Greedy probe | Optimal adaptive probe |
| --- | ---: | ---: | ---: |
| 80% | 18 | 9 | 9 |
| 90% | 23 | 11 | 11 |
| 95% | 27 | 12 | 11 |

The greedy probe minimizes the expected size of the surviving set after one more outcome. At eleven probes, its identification probability is 94.95%, compared with 95.05% for the optimal adaptive sequence. At six probes, the corresponding probabilities are 52.21% and 54.88%. Both methods require the known outcome class and the ability to run protected trials. The uniform-probe curve agrees with the independent offline compatibility calculation.
