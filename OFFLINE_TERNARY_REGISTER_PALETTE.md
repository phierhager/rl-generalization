# A missing command can dominate the gain loss at long horizons

In the sealed ternary register task, the correct command at each commitment depends on the sum of two independent binary reports and a carried three-state register. Executing a command can reset, advance or reflect the register. The terminal return is positive only after at least eight correct commitments in nine. The tested binary frame policies use two productive commands in any one executable program. Retained evidence about which two commands to use matters only if the resulting program covers the actions the decision requires. [Registered task](WIDE_TRANSFER_LIVE_ACTION_MEMORY_EXTERNAL.md) · [Command and payoff law](wide_transfer/live_action_memory_external_tasks.py)

Grant the controller the exact current reports, the physical register, and the correct state transition. The report residue takes values zero, one and two with probabilities one half, one quarter and one quarter. At every commitment, any omitted command is the uniquely correct action with conditional probability at least one quarter. This is true given all earlier outcomes and even if the controller chooses its permitted pair from the preceding history. The number of mistakes stochastically dominates a binomial count with the same horizon and a one-quarter mistake probability. The chance of remaining within one mistake is therefore at most 30.03% by the ninth commitment.

A dynamic program gives a tighter bound for each fixed pair. At each commitment it observes the exact residue, chooses an action from the pair or the reference command, updates the true register and adds a mistake if the action differs from the required one. After two mistakes the terminal payoff is zero. Otherwise, granting unit credit for every correct commitment gives an upper bound on normalized gain.

| Commitments | Best pair, stationary | Best pair, altered dynamics | Best pair, changed objective |
| --- | ---: | ---: | ---: |
| 9 | 22.20% | 17.95% | 20.30% |
| 18 | 1.97% | 1.21% | 1.47% |
| 36 | 0.0084% | 0.0029% | 0.0040% |

Granting all three commands in the same exact-information calculation gives 100% gain in every row. In the neutral qualification with actual noisy reports and stochastic payoff weights, the public-information witness attained at least 98.40% over all five laws. The bound applies to a fixed-pair program with otherwise unrestricted memory. The service's other proposal routes use different command rules. These calculations use the frozen task law and no registered scientific outcomes. [Exact dynamic program](wide_transfer/offline_ternary_register_palette.py) · [Palette and horizon comparisons](wide_transfer/offline-ternary-register-palette.csv) · [Held-out witness qualification](wide_transfer/live-action-memory-external-headroom.csv)
