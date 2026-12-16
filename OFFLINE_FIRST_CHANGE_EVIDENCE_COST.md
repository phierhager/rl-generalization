# Price the evidence needed before a risky post-change decision

The exact first-change frontier supplied the signal and harm laws. In the finite-sample comparison, fix a controller that deploys only on the first observable signal. Use independent protected resets under each declared changed condition to estimate joint harm, exposure, and harm among exposures. The favorable payoff on each permitted decision is supplied by the population fixture. [First-change frontier](OFFLINE_FIRST_CHANGE_SAFE_FRONTIER.md)

For a fixed policy and a specified adverse law, let $U_H$ bound joint harm, $L_D$ bound exposure from below, and $U_{H\mid D}$ bound harm conditional on exposure. Use exact one-sided binomial intervals and split a tail of $0.00005$ across the three bounds in every declared condition. If an unmodeled changed condition has mass at most $\epsilon$, permits any signal and causes harm on deployment, the following conditions give a sufficient robust certificate,

$$
(1-\epsilon)U_H+\epsilon\le .05,
\qquad
(1-\epsilon)L_D(.05-U_{H\mid D})\ge \epsilon(1-.05).
$$

The conditional check requires at least one exposure. With zero exposures the protected sample leaves its conditional probability unresolved. An independently verified structural zero would support a different inference. The comparison conditions on a fixed gate and charges all of its independent confirmation evidence. It requires the specified adverse challenge laws and an externally justified bound on unknown mass.

Compute exact finite-sample pass probabilities from the binomial exposure count and the conditional binomial loss count. Require 90% joint certification probability. Compare balanced and unequal allocations of 128 through 8,192 protected resets per adverse law. Count 128 interactions for a full reset or two interactions when the observed reading rules out deployment and authorizes early retreat. The allocation analysis uses the declared fixture rates to forecast cost; the certificate itself only uses observed counts. [Implementation](wide_transfer/first_change_evidence_cost.py)

| Known fixture and required harm bounds | Unknown changed mass | Least costly allocation at 90% power | Expected protected interactions with early retreat | Expected gain at that allocation |
| --- | ---: | ---: | ---: | ---: |
| Separated signals, unconditional | 0% | 1,536 and 4,096 | 30,618 | 86.70% |
| Separated signals, unconditional | 0.5% | 2,048 and 6,144 | 44,769 | 85.42% |
| Exclusive witness, unconditional | 0% | 256 and 256 | 1,024 | 88.00% |
| Shared safe context, both | 0% | 1,024 and 4,096 | 255,386 | 74.65% |
| Shared safe context, both | 0.5% | Target missed | — | — |

In the shared safe context with zero unknown mass, balanced allocation needed 4,096 episodes per adverse law and cost 424,100 expected interactions with early retreat. Focusing on the harder adverse law saved about 40%. The chosen unequal allocation had 91.04% certification probability. Its 82% gain when certified averaged 74.65% across successes and abstentions. At 0.5% ambiguity the largest certification probability with both limits was 82.71%, with 67.82% expected gain. Absent a trusted structural zero, the exclusive witness left both conditional tests unresolved at every sample size. [Exact power and costs](wide_transfer/first-change-evidence-cost.csv)

Direct enumeration of the two risk counts matched the binomial cutoff calculation. All 2,400 records reproduced byte for byte with SHA-256 `cebb41ba156e2fc90c66c208a429f9c4260821770c99b2d9d96bad40aa157892`.
