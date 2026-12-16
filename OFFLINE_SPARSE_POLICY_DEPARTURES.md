# Control how many counterfactual decisions interact

An offline policy can limit reliance on poorly measured interactions by deciding in advance how many decisions may differ from the logging policy. The locations can be randomized, and the substituted decision rule can still respond to observations. This changes the policy's trajectory distribution and the return-error directions that need validation. [Earlier projected return bound](OFFLINE_PROJECTED_RETURN_SHIFT.md)

Let $b$ be the logging and reference policy, $q_t$ a frozen alternative decision rule, and $\delta_t=q_t(A_t\mid H_t)/b_t(A_t\mid H_t)-1$ on logged histories. Require known logging propensities and support wherever the alternative can act. For an advance-selected set $S$ of decision times, use $q_t$ at those times and $b$ at the others. The signed trajectory weight relative to $b$ is

$$
W_S=\prod_{t\in S}(1+\delta_t)-1
=\sum_{\varnothing\ne A\subseteq S}\prod_{t\in A}\delta_t.
$$

This uses the full public history and permits latent state and action-dependent transitions. The same alternative rule must apply at a time across schedules. A hidden process can affect trajectories while the logged action probabilities remain valid conditional on public history. For terminal return $Y$, the relevant moments are $\mathbb E_b[Y\prod_{t\in A}\delta_t]$. The corresponding moments with a harm indicator give excess harm relative to the reference. Policies with at most $k$ departures depend only on moments of order at most $k$. A simultaneous confidence event for those moments supports selecting the schedule after validation. It also supports mixtures whose schedules are sampled before the episode. Properties of the environment that affect only higher orders cannot alter the gain of these policies.

## Exact allocation at the same expected displacement

In the independent fair binary logging fixture, the alternative forces the favorable sign at each chosen site. The products of signed actions are orthonormal. The forecast is additive and gives predicted gain $0.24s$ at mean departure fraction $s$. After resolving the additive terms, a policy that permits independent departures with probability $s$ has degree-$j$ coefficients $s^j$. A policy that chooses a uniformly random set of exactly $k$ departures has coefficients $\binom{k}{j}/\binom{H}{j}$. Mix the two adjacent counts when $Hs$ is noninteger.

For any distribution on schedules, the sum of degree-$j$ coefficients equals $\mathbb E[\binom{|S|}{j}]$. Equal coefficients minimize the squared norm at that degree for a fixed sum. A uniform choice of locations conditional on count gives equal coefficients. The adjacent-count mixture minimizes $\mathbb E[\binom{|S|}{j}]$ at fixed mean count because $\binom{k}{j}$ has nondecreasing successive differences for $j\ge2$. The resulting policy therefore minimizes each unresolved order's squared norm in this symmetric fixture. The argument also shows why an independent schedule can incur extra sensitivity through its chance of concentrating many changes in one trajectory.

Use the previous projected certificate with a 1% root mean square allowance for unresolved return error. The largest certified displacement is the largest tested fraction with a strictly positive lower bound on the 0.005 grid. All density calculations through eight decisions agreed with enumeration of traces and chosen sites. [Exact calculation](wide_transfer/fixed_deviation_extrapolation.py) · [Full grid results](wide_transfer/fixed-deviation-extrapolation.csv)

| Horizon | Largest independent fraction | Largest fixed-count fraction | Best independent lower gain | Best fixed-count lower gain |
| --- | ---: | ---: | ---: | ---: |
| 4 | 1.000 | 1.000 | 20.68% | 20.68% |
| 8 | 1.000 | 1.000 | 12.52% | 13.63% |
| 16 | 0.640 | 0.700 | 6.98% | 8.04% |
| 32 | 0.390 | 0.435 | 4.02% | 4.61% |
| 64 | 0.240 | 0.265 | 2.29% | 2.59% |

## Check what the finite log can certify

A second fixture combines additive gain, higher-order terminal interactions and stochastic harm. The fully optimized assignment gains 47.5 payout points and incurs harm with probability 26.2%. Validate schedules that replace at most two decisions using a fixed offline log. The moment certificate puts simultaneous empirical Bernstein bounds on the resolved payoff and harm moments and an exact binomial upper bound on reference harm. The direct comparison uses one full signed gain estimate and one absolute harm estimate per sparse policy, with simultaneous errors across the same bank. The direct estimates retain covariance among the different moments of a policy. Each method chooses its largest positive lower gain at a 5% harm limit. [Moment certificate](wide_transfer/sparse_intervention_certificate.py) · [Paired fixture](wide_transfer/sparse_intervention_certificate_development.py)

| Horizon with 32,768 logged trajectories | Moment-certified gain lower bound | Direct sparse gain lower bound | Direct harm upper bound |
| --- | ---: | ---: | ---: |
| 8 | 11.45% | 23.73% | 4.47% |
| 16 | 11.60% | 23.58% | 4.57% |
| 32 | 11.31% | 23.05% | 4.19% |

The moment method certified a single-decision substitution. The direct method selected the same two-decision substitution at all three horizons, with true gain 27 points and true harm between 3.15% and 3.46%. At 4,096 trajectories it certified a single substitution at horizons eight and sixteen. The shorter logs left several planned candidates unresolved. This example tests a fixed synthetic logging law and one alternative decision rule. It requires supported alternate actions, and the finite-log gain remains constrained by the size of the verified departure. [Paired records and enumeration](wide_transfer/sparse-intervention-development.csv)

## Trigger a bounded intervention on observed history

A frozen trigger can choose when to intervene using the public history before the action. Write the choice at time $t$ as $I_t(H_t)$. The density ratio is $L=\prod_t(1+I_t\delta_t)$. If the trigger permits at most $k$ substitutions on any trajectory, the signed expansion has no terms of order above $k$. If the logging probability of a supported alternative is at least $p_{\min}$, then $L\le p_{\min}^{-k}$ and $\operatorname{Var}_b(L)\le p_{\min}^{-k}-1$. The latter follows from $\mathbb E_b[L]=1$ and $L^2\le p_{\min}^{-k}L$. The range and variance bounds depend on the number of interventions even at long horizons. Independently validated triggers still need enough observations to distinguish their gain and harm. [Triggered certificate](wide_transfer/event_triggered_offline_certificate.py)

In a synthetic log, each episode has one productive event at a random public time. The first-clock candidate can act at time zero. The all-event candidate forces the favorable action at the event and has true harm of 5.60%. A third candidate acts only when the event has a fixed public group indicator. It gains 16.80 payout points with true harm of 3.58%. All three candidates replace at most one decision. The validation accounts for choosing among them. [Fixed candidate experiment](wide_transfer/event_triggered_offline_development.py)

| Horizon with 16,384 logged trajectories | First-clock gain lower bound | Group-triggered gain lower bound | Group-triggered harm upper bound |
| --- | ---: | ---: | ---: |
| 16 | 0.57% | 15.02% | 4.00% |
| 64 | −1.59% | 15.68% | 4.17% |
| 256 | −1.65% | 15.93% | 4.54% |

The group-triggered rule certified at all three horizons. The all-event rule failed the harm gate in every case. At 4,096 logged trajectories all three group-triggered harm bounds remained above 5%. The longer horizon stretches the delay to the event without increasing the number of decisions altered by the candidate. [Logged evidence and exact gains](wide_transfer/event-triggered-offline-development.csv)

When the safety target covers harm conditional on a policy intervention, apply the same trajectory weight to the joint harm and exposure indicator and to the exposure indicator alone. Divide the first upper bound by the second lower bound. A zero exposure lower bound leaves the conditional result unresolved. In a separate fixture, a rare-event policy has true unconditional harm 3.06% and true conditional harm 16.00%. With 32,768 logged trajectories its respective upper bounds were 3.43% and 20.72%. The common-event policy cleared both gates at 3.54% unconditional and 2.90% conditional. These estimates use a common error budget for gain, absolute harm, exposure and joint harm for each fixed candidate. [Conditional harm experiment](wide_transfer/event-conditional-certificate-development.csv)
