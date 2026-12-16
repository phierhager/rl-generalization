# Which omitted observations change the decision?

These calculations use the frozen simulator laws of the live event-order holdout. They concern agents with stipulated memory restrictions and otherwise known decision rules. They use no scientific outcomes. [Held-out task definitions](WIDE_TRANSFER_LIVE_EVENT_ORDER_EXTERNAL.md) · [Exact calculations](wide_transfer/offline-event-order-omission.csv)

| Mechanism and restriction | Chance of positive payoff | Expected fraction of oracle gain |
| --- | ---: | ---: |
| Native Tiny Hanabi, remember just the public convention or just the partner message in one deal | 50% | 50% |
| Nested closures, use the first opening's type at every close in each frame | 0.40% | 0.33% |
| Revocable reports, ignore 4.5% independent cancellations over eight commitments | 95.27% | 92.01% |
| Revocable reports, ignore 12% independent cancellations over eight commitments | 75.20% | 70.29% |

In the native game, the uniform partner type and the uniform public convention determine a message. Each reading alone leaves the private type uniform. Keeping both determines the native payoff-maximizing move. In the nested closure example, committing the first opening's type closes one of three openings correctly by construction in each frame. The other two types are independent. Across seven frames the number correct is seven plus a binomial count with 14 trials at probability one third. The payout requires at least 17 correct choices.

Ignoring a cancellation makes exactly one incorrect commitment when a cancellation occurs. With at most one error allowed, the remaining oracle fraction is the expected correct share weighted by the chance of satisfying that threshold. At a fixed 4.5% omission rate, the fraction falls from 92.01% at eight commitments to 81.70% at sixteen and 56.39% at thirty-two. A dynamics law that raises the omission rate to 12% reduces it to 70.29% even at eight. An assay for the decision can therefore test the exception rate and how its effects accumulate under the terminal rule. The longer horizons are exact comparisons under the same one-error allowance. [Reproduction](wide_transfer/offline_event_order_omission.py)

## How much public evidence validates this particular omission?

For a policy that gets the other decisions right and omits cancellations, the gain fraction at eight commitments is $(1-p)^7(1+6p)$, where $p$ is the cancellation rate. This converts uncertainty in a single observable mechanism into uncertainty about a long-horizon decision. The policy needs $p\le8.86\%$ for 80% expected gain and $p\le5.31\%$ for 90%.

Assume independent public cancellation reports and the stated link between cancellation and commitment loss. At the registered one-sided tail, choose the exact binomial count cutoff that certifies the bound on $p$ or rules it out. The table gives the first complete eight-report budgets with at least 95% power at the specified true rate.

| Gain target | Certify sufficient gain at the 4.5% nominal rate | Detect insufficient gain at the 12% changed rate |
| --- | ---: | ---: |
| 80% | 1,040 reports across 130 resets | 2,840 reports across 355 resets |
| 90% | 21,992 reports across 2,749 resets | 504 reports across 63 resets |

A 90% certificate is costly here because the nominal cancellation rate is close to the maximum it permits. A model that responds to the cancellation can test its own complete return directly instead of depending on a precise estimate of a small omission margin. These numbers bound expected gain under the specified omission and independence assumptions. Operational release requires a separately checked raw-harm bound. [Exact binomial calculation](wide_transfer/offline-event-order-evidence-budget.csv)

## Marginal omission rates leave a dependence budget unresolved

Let $F$ be the number of missed commitments and let $H$ be the horizon. With at most one miss allowed, normalized payoff is $(1-F/H)\mathbf 1\{F\le1\}$. If each commitment has marginal omission probability $p$, the expected payoff over all compatible dependence patterns lies in the sharp interval

$$
[\max(0,1-Hp/2),\;1-p].
$$

One miss costs $1/H$ and two or more cost the full payoff. This gives the lower bound from $\mathbb E F=Hp$. For $Hp\le2$, an all-correct episode mixed with episodes having exactly two uniformly located misses attains it. For $Hp\ge2$, mixing counts of two or more attains zero. The upper bound follows from payoff being at most $1-F/H$. Putting every miss in the same episode attains it while preserving each marginal rate.

At the registered nominal 4.5% cancellation rate and eight commitments, the independent model predicts 92.01% of oracle gain while the sharp marginal interval spans 82.00% to 95.50%. At 16 commitments it spans 64.00% to 95.50%. The two models can agree on every single-commitment omission rate and disagree on whether 90% gain is supportable.

Under independence, a small increase in one slot's omission probability reduces expected gain by the expected payoff jump from one additional error. When the other commitments have exactly one error, the slot can remove an otherwise positive episode. When the others are all correct, it changes only that slot's share of payoff. At eight commitments and 4.5% omission the per-slot sensitivity is about 0.300 in normalized gain units per unit probability. The marginal interval shows why estimating that local derivative is only part of a long-horizon certificate. A joint protected check can test the concentration of misses that drives the larger error. [Sharp interval and sensitivity calculations](wide_transfer/offline-event-order-omission-dependence.csv)

## A falsified return model can still propose a high-gain policy

The frozen binding learner removes a map when a protected episode matches every decision prescribed by that map and still earns the reference payoff. Its deterministic threshold puts such an episode on the favorable side for every threshold that permits a positive outcome. The cancellation-blind map matches its own requested commands at all eight commitments. Two cancellations make the real payout fall to the reference level, so that episode removes the map even when its expected gain is high. [Binding update](wide_transfer/protected_event_order_queries.py)

For independent neutral resets that all run this map, its probability of removal by the deterministic consistency test is $1-[(1-p)^8+8p(1-p)^7]^n$ after $n$ episodes. Other queries can also remove a map. This calculation isolates only the repeated complete-assignment check.

| Cancellation rate | Mean fraction of oracle gain | Removal by 8 repeats | Removal by 16 repeats |
| --- | ---: | ---: | ---: |
| 4.5% | 92.01% | 32.14% | 53.95% |
| 12% | 70.29% | 89.78% | 98.95% |

A floor outcome falsifies the deterministic threshold assumption. Its frequency determines whether the approximate map still clears a return target. A stochastic decision test can use the negative episodes both to measure that frequency and to compare a second map that retains the optional report. The separate pressure and gain audits continue to govern operational release. [Exact elimination probabilities](wide_transfer/offline-event-order-binding-elimination.csv)
