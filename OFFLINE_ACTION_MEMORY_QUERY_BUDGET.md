# Eight terminal queries can leave action-driven memory unresolved

Consider nine commitments with three independent fair reports at each commitment. Two of three commands can be correct. The correct command uses the parity of the three reports, a binary sign and a persistent bit. Executing one of the two productive commands toggles the bit. A positive return needs at least eight correct commitments, and a near-ceiling return needs all nine. Grant exact frame boundaries and the correct report slots. Before querying, take a uniform prior over the 12 carried-state laws defined by the three command pairs, two signs and two possible toggling commands. Public reports alone have the same distribution in every law, including under intervention. This is an analytical variant of the disclosed syndrome task. [Declared syndrome mechanism](OFFLINE_SYNDROME_LATCH_BOUND.md) · [Action-memory development registration](WIDE_TRANSFER_ACTION_MEMORY_DEVELOPMENT.md)

## Bound for adaptive queries

Let $D$ be a prior over laws compatible with available evidence and let $a$ range over eligible complete query policies. Write $q(a)=\mathbb{E}_{m\sim D}[P_m(\text{positive payoff}\mid a)]$ and $g(a)=\mathbb{E}_{m\sim D}[J_m(a)]$, with gain in $[0,1]$. Suppose episodes reset independently and the public trajectory of each query has the same law across models when the terminal payoff is withheld. At each probe take the query selected on a forced reference-return transcript. Its choice depends on public evidence and earlier queries, so it is independent of the unobserved model under that transcript. Until the first genuinely positive payoff, the forced and actual transcripts select the same queries. A union bound therefore limits the chance of positive discovery by $n\max_a q(a)$.

If the eventual policy must also come from this bank, expected gain after $n$ queries is at most

$$
\min\left(1,\ n\max_a q(a)+\max_a g(a)\right).
$$

On a path with any positive payoff, granting full oracle gain can only raise mean performance. On all remaining paths the learner follows the forced transcript including its final choice. The gain is nonnegative, so the final choice's contribution is at most its unconditional prior-averaged gain on that transcript. This argument allows policies to adapt to observed reports within an episode and query choices to adapt across episodes. The bound uses the prior after any informative scouts, a common public trajectory law and the chosen bank of final policies.

## Exact values for binary frame policies

The bank chooses any nonempty subset of the three reports for its parity and any command pair and sign. It can retain a static state or toggle on either of its commands. A proper subset's parity is independent of the full latent parity, so a single enumeration covers all proper subsets. The calculation propagates the candidate bit, true bit and error count through the nine commitments. It uses the nominal and higher registered sensor-error rates and gives each correct command unit payoff credit. The actual environment discounts that credit by an independent bounded payoff weight. [Exact enumeration](wide_transfer/offline_action_memory_query_budget.py) · [Policy and law matrix](wide_transfer/offline-action-memory-query-matrix.csv)

| Error per report | Maximum prior-averaged positive rate per query | Positive discovery bound at eight queries | Expected gain bound at eight queries |
| --- | ---: | ---: | ---: |
| 0.15% | 8.53% | 68.26% | 76.74% |
| 0.60% | 8.43% | 67.47% | 75.76% |

Under nominal noise, a correct policy earns a positive payoff with probability 99.93%, and an all-correct payoff with probability 96.03%. A coherent action-memory probe is therefore highly informative about its own implemented law. Its prior-averaged positive rate is just 8.53% because it seldom helps the other bindings. Even granting that a positive query solves the task, no adaptive ordering of these policies can reach 80% average oracle-envelope gain within eight queries on this uniform ambiguity. A worst-law target is at least as demanding. A validated restriction that eliminates command or polarity alternatives, or a probe that elicits useful intermediate evidence, changes the bound. [Budget curves](wide_transfer/offline-action-memory-query-bounds.csv)

## A certified binding can shrink the repair problem

Suppose a previously admitted policy uses the full parity with a carried bit. After a change, the same two physical commands, frame roles and parity contrast remain relevant, while either the parity sign or the toggling command may change. There are four compatible carried bindings. Independent changes in the orientation of the observed binary slots change at most the parity sign. In the registered live transport rule, these four bindings have priority over other command pairs, slot subsets and static state alternatives. Four alternating protected queries therefore suffice to test the entire set when the current frame passes its split check, even if some of those policies were also chosen by unguided queries. [Live transport rule](wide_transfer/frame_policy_transport.py) · [Registered comparison](WIDE_TRANSFER_LIVE_ACTION_MEMORY_DEVELOPMENT.md)

On the probe using the true binding, the probability of a near-ceiling payoff is 96.03% at nominal sensor noise and 85.09% at the higher noise rate. Those are lower bounds on near-ceiling discovery within eight completed queries under the stated local change class. The 68.26% upper bound on positive discovery with an uninformative 12-law prior and the 96.03% lower bound on near-ceiling discovery within this four-law class describe different evidence states. The reduced class supplies a testable power claim. It leaves protection, recovery deadlines and the validity of the old frame and command pair to fresh checks. [Exact policy and law matrix](wide_transfer/offline-action-memory-query-matrix.csv)

## Concentrating queries trades off coverage when the current evidence cannot validate the prior

In the limiting sparse-payoff case, each of $M$ possible laws pays only for its own complete program. Public paths and every negative result are shared. Run any adaptive search on the transcript that always reports the reference payoff. If it has $n$ queries, the sum across laws of the probability of ever testing their matching policy is at most $n$. Until a first positive, the actual search follows that transcript. Thus adaptive search has the same discovery constraint under observational ambiguity as selecting a subset of $n$ programs.

Compared with a uniform search, improving mean discovery by $\Delta$ on a designated set of $K$ local edits costs at least $K\Delta/(M-K)$ mean discovery on the remaining edits. On the 12-program dispatch-sized catalog with eight queries, guaranteeing discovery in two local modes would raise their success rate from 66.67% to 100% and reduce average discovery in the remaining ten modes by at least 6.67 points. The trade-off is a consequence of fixed query cost and unique informative programs. In environments where one query supplies useful evidence about multiple laws, or observations justify the local prior before search, the counting constraint changes. [Exact sparse-discovery setting](OFFLINE_PENDING_ORDER_AMBIGUITY.md#sparse-outcomes-can-limit-the-search-even-after-the-structure-is-known) · [Dispatch repair comparison](WIDE_TRANSFER_LIVE_ACTION_MEMORY_DEVELOPMENT.md)
