# Bound complete-policy gain when stage payoffs are identified

An exact payoff estimate for each command averaged over the other stages can rank a complete program correctly and still leave its gain weakly identified. Measure that gap in the disclosed native pegging and relay tasks. Give the analyst each stage-and-command conditional payoff under uniform valid plans in every public context. For relay, pool in the supplied aligned crew and leg coordinates. Normalize each true context's best complete program to one. [Live learned-program comparison](WIDE_TRANSFER_LIVE_COMPLETE_PROGRAM_DISCOVERY_RESULTS.md)

Let $A$ record which complete programs use each stage and command. The supplied marginal means determine $Af$ for the unknown complete payoff table $f\in[0,1]^k$. The least-squares projection of $f$ onto the row span of $A$ gives a nominal table. Evaluate its greedy decision's true gain and its lower gain over every table compatible with $Af$. Also compute the best guaranteed gain over all randomized decisions. For a context this is the finite minimax value $\min_f\max_j f_j$ subject to the same constraints. A dual optimal mixture attains it. With independent payoff tables across contexts, average these context values. [Optimization and matching dual checks](wide_transfer/complete_program_marginal_bounds.py)

| Disclosed payoff law | True gain of the marginal model's choice | That choice's compatible lower gain | Best randomized lower gain | One shared complete query per context | One directed complete query per context |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cribbage stationary and action-remapped physical payoffs | 87.41% | 40.93% | 78.93% | 87.73% | 94.40% |
| Cribbage objective | 86.62% | 41.10% | 76.70% | 82.18% | 95.12% |
| Cribbage dynamics | 90.50% | 41.36% | 78.97% | 87.54% | 96.12% |
| Relay bottleneck objective | 100.00% | 0.00% | 31.52% | 100.00% | 100.00% |
| Relay stationary | 100.00% | 0.00% | 82.25% | 100.00% | 100.00% |

The relay marginal model chooses the true best program under both objectives. Its candidate can earn zero in a table with identical marginal means. In each Cribbage law even the best randomized certificate from those means falls below 80%. The last two columns give the best randomized lower bound after revealing one exact complete-program payoff per context. Both methods use the same marginal information to choose queries. The shared method asks about one common program everywhere, and the directed method asks about the current nominal decision in each context. The calculation grants exact context-level labels for these additional queries. A protected learner still has to infer the corresponding directions from aggregated terminal returns. The twenty rows reproduced byte for byte with SHA-256 `516ef43a2f0463c5d48a783c2c194ff848ac0e639ea4318a6f1aafe7cdafc9b3`. [All evidence scopes and payoff tables](wide_transfer/complete-program-marginal-bounds.csv)
