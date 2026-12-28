# Charge unmodeled successors to the policy that can reach them

A transition model can fit the usual successor very accurately and still lose most of its reliability over a long plan. Keep probability for the first successor outside the tested representation. Its consequences can remain unrestricted within known payoff bounds. Plan against that exit probability and preserve the reference as an available decision.

## A finite-horizon certificate

At each ordinary public history $h$ and command $a$, suppose evidence supplies an upper bound $u(h,a)$ on the conditional chance of an out-of-model event. Let $Q$ describe the ordinary transition conditional on continuing inside the tested representation. For a frozen policy, generate histories under $Q$ and write $S=\prod_t(1-u(h_t,a_t))$. If the lowest possible payoff following exit is $L$ and the ordinary terminal payoff is $G\geq L$, use

$$
\Pr(\text{exit})\leq 1-\mathbb E_Q[S],
\qquad
J(\pi)\geq L+\mathbb E_Q[S(G-L)].
$$

To see the bounds, along each ordinary history multiply the conditional survival probabilities. Replacing any conditional exit rate by its upper endpoint decreases the product. Since $G-L$ is nonnegative, the same endpoint model gives the worst exit probability and the lowest return. All exits can take the worst allowed payoff in that model. The conditional bounds can vary with the entire public history. They do require the specified within-representation transition law and simultaneous validity on the histories the policy uses. If that law is uncertain, its ambiguity must also enter the comparison.

Consider a known constant reference and ordinary terminal payoffs at least as high as that reference. Then exit probability bounds the chance of harm. If exit can occur only after a deviation, the probability of a first deviation is independent of exit hazards. The conditional harm bound divides the exit probability by that exposure probability. When the ordinary state, including payoff-relevant memory, is finite, plan with occupancy variables for histories still inside the representation. These flow through the substochastic transition $(1-u)Q$. Total exit probability and probability of first deviation are linear in the surviving occupancy. The 5% conditional bound is a linear inequality comparing these two masses. [Exact occupancy implementation](wide_transfer/offline_first_exit_certificate.py)

## A matched horizon calculation

An independent binary cue is observed before each command. The active command earns one or two credits according to the cue and has a conditional exit bound of 0.1% or 2%. The reference commands earn zero and have no exit. If every successor stays inside the model, the terminal payoff is total credit divided by twice the horizon. After exit it can be as low as −1. The no-exit oracle earns 0.75. Compare full activity, a single activity rate chosen to satisfy both harm limits, and the best policy that can also use the cue and accumulated credit.

| Horizon | Harm under full activity | Worst-case gain under full activity | Gain at 5% with constant activity rate | Gain at 5% with contextual certificate |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 4.13% | 67.53% | 67.53% | 67.53% |
| 16 | 15.54% | 47.60% | 16.44% | 31.51% |
| 32 | 28.66% | 24.67% | 5.71% | 23.98% |

At horizon 32 the contextual policy preserves 31.97% of the oracle gain while capping conditional and unconditional harm at 5%. The single-rate policy retains 7.61%. Both calculations use the same local evidence. The difference comes from choosing where to incur risk and accounting for the value already earned on that history. The contextual optimum was independently confirmed by dynamic programming at the dual prices. Enumerating all 256 deterministic policies at horizon two and optimizing mixtures also reproduced the occupancy solution.

This population fixture gives the local rate bounds as inputs. For comparison, with a single shared rate and zero observed exits, a one-sided exact 95% bound requires 1,869 independent opportunities to certify a uniform hazard small enough for 32 actions at 5% episode risk. For two separately bounded rates with a split error budget, the corresponding sufficient count is 2,302 per rate. These counts assume independent sampled opportunities for each binomial bound. Within-episode reuse or a pooled structural bound needs its own justification. A development test can measure both model exits and their impact on the proposed policy, keeping a full fresh return audit for the gain and harm claims.
