# Certify an offline decision under bounded hidden selection

The previous sparse-intervention certificate uses known logging propensities. For a single public event, a second approach bounds how much hidden state could change the meaning of the observed samples. It uses the logged action, terminal return, and terminal harm without fitting transition dynamics or a behavior policy. [Sparse intervention results](OFFLINE_SPARSE_POLICY_DEPARTURES.md) · [Certificate](wide_transfer/event_odds_sensitivity.py)

Let $S$ be a public group determined before the event action. The candidate forces action $1$ in its selected groups and uses the reference elsewhere, including after the event. Within each group, assume consistency and that a latent state $U$ suffices to remove selection bias for the potential outcome of action $1$. The odds of the logger choosing action $1$ given $S,U$ can differ from the odds given $S$ by a factor of at most $\Gamma$ in either direction. The bound covers the latent states on which the candidate would change the decision.

By Bayes' rule the density ratio of $U$ among logged action-$0$ trajectories relative to logged action-$1$ trajectories in group $s$ lies in $[1/\Gamma,\Gamma]$ and has mean one under action $1$. For an outcome $Z\in[0,1]$ with mean $m$ among observed action-$1$ trajectories, this gives

$$
\max\{m/\Gamma,\ 1-\Gamma(1-m)\}
\le \mathbb E[Z(1)\mid S=s,A=0]
\le \min\{\Gamma m,\ 1-(1-m)/\Gamma\}.
$$

The bounds follow by applying the density ratio separately to $Z$ and $1-Z$. For binary outcomes they are attained by weighting the two outcome categories. The calculation applies to normalized terminal payout and the harm indicator. The difference in value is the sum over the selected groups of the logged action-$0$ mass times the difference between the transported payout and the observed action-$0$ payout. Absolute harm is observed harm among all unchanged decisions plus transported harm among the changed ones. To bound harm conditional on reaching a chosen group, keep the same transported harm and divide an upper bound on joint trigger and harm by a lower bound on the trigger probability. Missing evidence for a forced action gives vacuous outcome bounds for that group.

One simultaneous confidence event covers all declared groups and candidate scopes. Use exact binomial bounds for event masses and harm and empirical Bernstein bounds for conditional payouts. Transform that same confidence event for any $\Gamma\ge1$. Larger $\Gamma$ weakens each gain lower bound and raises its harm upper bounds. The largest $\Gamma$ a policy can tolerate measures how much hidden selection the certificate permits. Establishing that this allowance covers the actual hidden selection requires evidence beyond the observational log.

## Same log, different consequences

The development fixture has three public groups with different action frequencies and terminal outcomes. Construct three worlds with exactly the same observed group, logged action, payout and harm law. Change the payout and harm that action $1$ would have produced among the episodes logged with action $0$. Their maximum hidden odds factors are 1, 1.82 and 12.50. The best truly safe scope gains 23.30 points in the invariant world, 14.98 points in the moderate world, and zero in the reversal world. In the reversal world, substituting in all groups instead loses 10.98 points and yields 12.31% harm. [Reproducible fixture and latent-law construction](wide_transfer/event_odds_sensitivity_development.py)

Each validation chooses among all seven nonempty scopes and requires positive lower gain, unconditional harm at most 5%, and conditional harm at most 5%. The gain and harm columns average the bounds from accepted scopes. Each sample size uses eight independently seeded logs. [All 1,008 evaluated scopes](wide_transfer/event-odds-sensitivity-development.csv)

| Logged trajectories | Hidden odds allowance | Releases | Mean gain lower bound | Mean conditional harm upper bound |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 1 | 8/8 | 7.65% | 3.85% |
| 4,096 | 2 | 0/8 | — | — |
| 16,384 | 2 | 8/8 | 1.55% | 3.71% |
| 65,536 | 1 | 8/8 | 19.74% | 2.18% |
| 65,536 | 2 | 8/8 | 4.68% | 3.73% |
| 65,536 | 3 or 13 | 0/8 at each | — | — |

At 65,536 trajectories and $\Gamma=1$, the lower bound certifies 84.7% of the invariant world's oracle gain, and the same decision has 12.31% harm in the reversal world. At $\Gamma=2$ all eight logs certify the same two groups. Their actual gain in the moderate world is 11.42 points with 2.01% conditional harm. At an allowance of 13, which includes the reversal world, the certificate abstains at every sample size. The conclusions therefore depend on the decision-specific selection bound even with complete observed overlap and a large log. The binary transport formulas matched linear programming over 30 cases, and an independent rerun reproduced all 1,008 rows byte for byte. [Development records](wide_transfer/event-odds-sensitivity-development.csv)

## Scaling to more than one selected decision

With known observable logging propensities, bound hidden selection only at the decisions the candidate changes. At a changed binary decision, let $p_t$ be the observed propensity of the recorded action and $b_t$ its propensity conditional on the latent state. The odds allowance $\Gamma_t$ implies

$$p_t+(1-p_t)/\Gamma_t\ \le\ p_t/b_t\ \le\ p_t+(1-p_t)\Gamma_t.$$

The observable trajectory weight $\ell$ multiplies the candidate-to-observed-logger ratios where the trigger acts. The true weight uses the latent-state logger at those same decisions. With a pathwise cap of $k$ changes, the true weight lies between $\ell M_-$ and $\ell M_+$, where the two multipliers are products of the indicated lower and upper factors at at most $k$ times. Both the true weight and the observable weight have mean one under the log. For return $Y\in[0,1]$, lower bounds on improvement are $\mathbb E[(\ell M_- - 1)Y]$ and $\mathbb E[(1-\ell M_+)(1-Y)]$. The same weight envelope bounds harm. This argument uses the registered action propensities and consistency of the continuation after a substituted action. It allows hidden selection elsewhere in the history. [Supported trajectory weights](OFFLINE_SPARSE_POLICY_DEPARTURES.md#trigger-a-bounded-intervention-on-observed-history)

For an exact check, let each selected time have an independent fair latent bit $U_i$ and a logger that selects $A_i=U_i$ with probability 0.6. The observable action probability is one half and the hidden odds allowance is 1.5. Force action $1$ at the selected times. The terminal payoff is $0.16+0.50\sum_i A_iU_i/k+0.24\prod_i A_iU_i$. Enumeration gives the following population gains, so sampling error does not affect this comparison.

| Changed decisions | Gain assuming no hidden selection | True gain | Gain lower bound at allowance 1.5 |
| ---: | ---: | ---: | ---: |
| 1 | 22.20% | 14.80% | 12.30% |
| 2 | 21.48% | 13.84% | 4.78% |
| 3 | 19.54% | 12.35% | −2.03% |
| 4 | 17.92% | 11.31% | −7.51% |

Additional untouched decisions integrate out of this fixture. At the same hidden odds allowance, the bound verifies a positive gain for two changed decisions and leaves three unresolved. The gain envelope is conservative because it permits all changed propensities to move in the same adverse direction.
