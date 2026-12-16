# Combine compatible return queries within one protected trial

A sparse terminal reward can require testing a complete decision binding. A world may constrain only part of that binding. Suppose a complete protected trial assigns commands to a set of public decision slots. Each candidate world specifies a partial assignment that is both necessary and sufficient for its informative positive outcome. Commands at the remaining slots leave that outcome unchanged. Assume that protected negative records provide no other way to distinguish the worlds.

Two partial assignments conflict when they require different commands at a shared slot. A complete trial can test any group of pairwise compatible assignments by executing their union. Conversely, a single trial cannot satisfy two conflicting assignments. The minimum number of fixed trials that guarantees a positive record in every world is therefore the chromatic number of the conflict graph. The same lower bound applies to adaptive trials with a worst-case deterministic guarantee. Follow their shared negative history until the first positive record. The trials on that history must cover every world. This bounds the queries needed to find a payoff under the specified structure. Independent outcome and harm checks still govern release. [Exact search](wide_transfer/offline_compatible_query_cover.py)

| Possible worlds | Trials for isolated tests | Trials with compatible tests |
| --- | ---: | ---: |
| One of three active roles, each with an unknown three-command permutation | 18 | 6 |
| Five partial bindings with conflicts forming a cycle | 5 | 3 |

In the first example, each role's six bindings conflict, and roles constrain disjoint slots. Any fixed query can test one binding per role. With an eight-trial budget, a symmetric serial schedule guarantees only a 44.44% probability of reaching positive evidence in the worst world. The six-query cover reaches every world in the deterministic model. If independently reset compatible trials reveal the payoff with probability at least 80%, two tests per binding give at least 96% discovery probability. Testing one hypothesis at a time uses 36 trials and the compatible schedule uses 12. In the cycle, all neighboring conflicts are pairwise, yet two queries cannot cover the five worlds. [Calculation](wide_transfer/offline-compatible-query-cover.csv)

For stochastic evidence, suppose query $q$ supplies a verified lower bound $p_{qi}$ on an informative result in world $i$. For a fixed sequence of independent resets, counts $x_q$ meet the per-world miss target $\delta$ if

$$
\sum_q x_q[-\log(1-p_{qi})]\ge -\log\delta
$$

for every plausible world. A query with $p_{qi}=1$ covers the world immediately. Optimizing interaction cost under these constraints groups queries according to which decision possibilities they can test within the available budget.

Extra assignments outside the active role must leave its payoff and exposure law intact. A matched omission test can compare the union with versions that each leave one assignment unused. If assignments interfere through shared state or timing, the measured response of the union must be used directly. A zero-payoff record can also reflect a wrong candidate class or an incomplete query bank. Its power to rule out a decision depends on the verified coverage of the trial sequence.
