# A near-optimal rollout can leave most decisions unidentified

In the external engineering histories, Banqi and network investment both produced exploratory returns above 99% of their available oracle gain. Neither produced an operating policy in those histories. The distinction can arise even with deterministic returns and a safe exploration interface. [Signed engineering replay](DELAYED_JOINT_REPLY_EXTERNAL_ENGINEERING.md)

Suppose each reset samples a public context uniformly from $K$ possibilities. One of $L$ complete action sequences in that context attains the oracle gain. The winner is independent and uniform across contexts. Every other sequence earns the same positive fraction $g$ of oracle improvement. A protected reset can test one sequence and observe its exact return. After $m$ trials in one context, the best attainable chance of choosing its winner is $min(1,(m+1)/L)$. Testing distinct sequences attains this bound. Along a history of unsuccessful trials, any method can eliminate at most one alternative per observed return, and its final policy can choose one of the surviving alternatives.

After $n$ protected trials, the visit count for a random deployment context has a binomial distribution with parameters $n$ and $1/K$. The expected improvement of the best adaptive learner in the disclosed class is $g+(1-g)\mathbb{E}[\min(1,(M+1)/L)]$. The probability that uniform exploration sees at least one winning trajectory is $1-(1-1/L)^n$. The latter probability is independent of how many contexts must be served. For the same reset budget, a shared winner across contexts reduces the discovery problem to one context.

| Exact illustrative class | Training resets | Chance uniform exploration finds a winner somewhere | Best deployment gain | Resets for 80% expected deployment gain |
| --- | ---: | ---: | ---: | ---: |
| 96 contexts with 15 alternatives and independent winners | 236 | Above 99.99% | 42.29% | 981 |
| Same alternatives with one shared winner | 236 | Above 99.99% | 100.00% | 11 |
| 64 contexts with 243 alternatives and independent winners | 188 | 53.94% | 26.22% | 11,341 |
| Same alternatives with one shared winner | 188 | 53.94% | 83.33% | 178 |

The calculation sets the positive return of all other policies to 25% of oracle improvement. It measures the value of decision-relevant transfer under clearly specified alternatives. The engineering tasks can contain usable shared structure, so their observed reward maxima cannot by themselves determine which row is relevant. The complementary evidence is how much deployment mass lies in contexts whose best actions share experimentally validated consequences. [Exact comparisons](wide_transfer/contextual-reward-discovery-bound.csv) · [Reproduction](wide_transfer/contextual_reward_discovery_bound.py)
