# When does terminal feedback identify the objective?

The held-out separator learner abstained in every law despite a public witness that earned more than 98% of available gain. In the disclosed task, the graph and commands have the same public dynamics under both candidate objectives. Only the terminal payout can distinguish which destination must be disconnected. This diagnostic supplies the public graph codebook and the two possible objectives. It measures how logging and intervention choices affect identification after those structural hypotheses are available. [Held-out failure](WIDE_TRANSFER_TARGETED_ROLE_EXTERNAL_RESULTS.md) · [Reproduction](wide_transfer/separator_goal_evidence.py)

For a graph preview in block $t$, let $S_{g,t}$ contain the minimum-cost removal masks for destination $g$. The admissible binary commands can generate 64 masks per block. Under uniform independent logging, complete success has probability $\prod_t (|S_{g,t}|/64)$. A successful output common to both goals has the same expression with $S_{7,t}\cap S_{8,t}$. Given a public preview and the logged commands, the two deterministic success predictions disagree exactly when one goal's mask sequence succeeds and the other's fails. The probability of a discrepancy is $p_7+p_8-2p_{\cap}$. [Computed reset-bank analysis](wide_transfer/separator-goal-evidence.csv)

| Evidence on the 4,096-reset disclosed bank | Probability |
| --- | ---: |
| One uniform complete log distinguishes the two goals | $1.92\times10^{-7}$ |
| At least one rewarding trajectory in 128 uniform logs, either goal | About 0.00126% |
| A common optimal mask sequence exists under both goals | 3.56% |
| One directed rollout distinguishes when aiming at destination 7 | 98.51% |
| One directed rollout distinguishes when aiming at destination 8 | 98.36% |

For independent resampling of that reset bank, 15,597,026 uniform logs give a 95% chance of at least one separating outcome. The directed policy fixes a destination before reset. At the first commitment in each block, it chooses a currently visible minimum mask outside the other goal's set whenever possible. The two payout predictions diverge if any block supplies such a mask. The choice uses the current preview and carries no information from later blocks. Both directed probes matched all 512 complete simulator replays of the two ordinary laws. The preview and all pre-payout observations also matched across the paired laws. [Matched simulator checks](wide_transfer/separator-goal-evidence-replays.csv)

The comparison uses exact mask enumeration on a finite empirical bank and a specified two-objective hypothesis. It measures evidence about that hypothesis under the ordinary interface. Structural discovery, unfamiliar goals, and the adverse pressure mechanisms still require independent evidence. A terminal observation that separates two incompatible policy values can be far more informative than broader coverage of irrelevant trajectories. [Decision-separation principle](PRINCIPLE.md#measure-how-much-evidence-a-near-oracle-decision-needs)
