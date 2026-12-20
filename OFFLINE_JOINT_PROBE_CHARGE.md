# Bound the protected evidence cost of choosing among safe policies

Two policies can require different counterfactual checks. A query budget that suffices to distinguish any pair of laws separately can fail when one learner has to handle all the alternatives. The earlier one-policy deadline bound and the multi-policy release-information bound separate these effects. The calculation here combines the release distributions with the charges and likelihoods of the available protected queries. [Single-policy deadline bound](OFFLINE_DEADLINE_IDENTIFICATION_FRONTIER.md) · [Required release information](PRINCIPLE.md#bound-the-information-required-by-a-release-decision)

For law $i$, let $q_i$ be the learner's distribution over the candidate bank including retreat. Let $g_i$, $h_i$, and $e_i$ be the corresponding expected gains, absolute harm probabilities, and exposure probabilities. Requiring fraction $\eta$ of oracle gain $G_i$ and a 5% harm cap gives

$$
q_i^\top g_i \ge \eta G_i,\qquad
q_i^\top h_i \le .05,\qquad
q_i^\top(h_i-.05e_i)\le 0.
$$

Suppose the starting evidence has the same law in every case. On an independent protected reset, query $a$ has cost $c_a$ and returns an observation with law $P_{ia}$ in world $i$. Write $n_{ia}$ for its expected number of uses under world $i$. The chain rule for relative entropy and data processing through the final release give, for every ordered pair,

$$
D_{\rm KL}(q_i\Vert q_j)\le\sum_a n_{ia}D_{\rm KL}(P_{ia}\Vert P_{ja}),
\qquad \sum_a c_a n_{ia}\le B.
$$

The chosen query, stop decision and release randomization have the same conditional rules at a given public history. Only the observed outcomes contribute to the divergence. A shared hard budget $B$ therefore imposes these expected-charge constraints even for adaptive rules. If the starting log has distinct laws $L_i$ and $L_j$, their divergence adds to the first right-hand side. Exact aliases require equal release distributions. For full-support query laws, a policy whose release probability is forced to zero under one world by its conditional harm limit is also excluded under every other world at a finite deadline. [Implementation](wide_transfer/joint_probe_charge.py)

Minimize $B$ over all the release distributions and expected query costs. For probability vectors $p$ and $r$, each finite vector $z$ gives the valid lower bound $D_{\rm KL}(p\Vert r)\ge p^\top z-r^\top(\exp z-1)$. Adding a shared linear constraint for each such bound gives a lower bound on the original charge requirement. For known probe laws the program finds the least evidence compatible with its information inequalities. Learning those laws, the ability to generate the bank, and the attainability of each proposed release distribution require further evidence. The same budget analysis with estimated probe laws needs upper bounds on their divergence to retain a valid lower bound on required charge.

| Supplied law and policy bank | No-evidence gain | Strongest separate pair, 80% | Joint lower bound, 80% | Joint lower bound, 90% |
| --- | ---: | ---: | ---: | ---: |
| One candidate, two disjoint probes for its failure modes | 52.50% | 81.62 | 163.24 | 271.81 |
| Three specialists with different failures | 0.00% | 0 | 50.32 | 56.61 |
| Same specialists with exactly aliased evidence | 0.00% | 0 | Unattainable | Unattainable |
| A common policy earns 92% in every law | 92.00% | 0 | 0 | 0 |
| Previously disclosed branching, 12 decisions | 76.51% | 0 | 1.23 | 8.30 |
| Previously disclosed branching, 24 decisions | 74.23% | 0 | 2.00 | 9.59 |

The three-specialist fixture assigns one distinct dangerous policy to each law. Every pair shares a winning specialist. The complete group has zero safe gain with aliased evidence, and informative 16-interaction probes still impose a positive lower bound. Symmetry makes the required release distribution harm the current world with probability $d=.05c$ and select each of its safe specialists with probability $(c-d)/2$, with $c=\eta/.9$. The best use of charged probes in the relaxation is to interrogate the true world's discriminating channel. The resulting closed form agrees with the linear lower bound. In the one-candidate case the two probes identify disjoint alternatives, and the favorable world must pay for both. Its joint bound is twice the strongest separate pair. [Reproducible table](wide_transfer/joint-probe-charge.csv)

For the archived branching problems, the full adaptive calculation requires four and five unit-cost probes at the 80% target. Rounding the necessary bounds up gives two in both cases. At 90%, the information bound rules out deadlines of eight and nine probes. The full adaptive calculation requires 15 and 16 probes. At the preceding budgets the simultaneous safe frontiers are 89.991971% and 89.620658%. The archived objectives, policies and probe likelihoods were supplied to both calculations. [Original adaptive branching benchmark](wide_transfer/offline-joint-shift-probes.csv) · [Extended frontier](wide_transfer/joint-probe-charge-frontier.csv)

The longer-horizon calculation optimizes mixtures of previously computed decision rules, then uses the mixture program's dual weights to seek a rule that improves the gain or harm constraints. A backward pass over query counts finds the rule with the largest weighted payoff. Any feasible mixture furnishes a gain lower bound, and the best weighted rule furnishes an upper bound. The final bounds are within $10^{-8}$ on all 34 branching cases. They reproduce all 18 earlier points and agree with the full history-flow solver on 48 additional small checks with heterogeneous query costs and stochastic harms. [Protected decision solver](wide_transfer/adaptive_probe_columns.py)
