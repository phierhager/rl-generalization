# Use shared histories to reduce uncertainty in a policy comparison

Two fixed policies can follow the same public history until choosing different actions. Assign one policy with a fair coin, and record the first disagreement and the complete return. The coin can be drawn before reset. It remains independent of the observed prefix and the first disagreement because both policies follow the same actions before that point. Episodes without a disagreement supply zero to the gain comparison. [Independent comparison procedure](wide_transfer/decision_switch_audit.py)

Let $H$ be the public history at disagreement, $Z$ indicate assignment to the candidate, and $Y$ be the observed terminal return. Choose a fixed bounded function $c(H)$ before observing the audit outcomes. Score a disagreeing episode as

$$
S=(2Z-1)(2Y-c(H)).
$$

If $m_0(H)$ and $m_1(H)$ are the conditional policy means, the conditional expected score is $m_1(H)-m_0(H)$ for every choice of $c$. With conditional return variances $v_j(H)$, the score's conditional variance is

$$
2(v_0(H)+v_1(H))+[m_0(H)+m_1(H)-c(H)]^2.
$$

The optimal center is twice the pooled conditional mean of randomized returns. A learner can estimate it from aggregate protected evidence. It can leave the causal difference unresolved until the independent comparison. A poorly transferred center changes the precision while the randomization still identifies expected gain. With payouts in $[0,1]$, bounding the center in $[0,2]$ keeps the score in $[-2,2]$ for independent or sequential bounded-mean tests. The verified intervention and joint gain and harm requirements still determine operational release. [Protected audit tests](wide_transfer/protected_prefix_evidence.py)

## An exact evidence calculation

In the fixture the policies differ on three quarters of resets. At those decisions, the two equiprobable public histories have reference and candidate means of $(0.24,0.30)$ and $(0.64,0.70)$. Each complete return has independent symmetric noise of 0.09. The candidate improves expected return by 0.045. Reversing the policy means creates a harmful alternative with the same pooled centers. The table gives exact positive-estimate frequencies over 24 independent comparisons. Ties do not produce a positive estimate.

| Center | Score variance per reset | Positive estimate with +0.045 gain | Positive estimate with −0.045 gain |
| --- | ---: | ---: | ---: |
| Zero | 0.807675 | 59.46% | 40.35% |
| Single pooled center | 0.144975 | 71.32% | 27.92% |
| Correct public-history centers | 0.024975 | 90.67% | 6.92% |
| Public-history centers exchanged | 0.504975 | 61.86% | 37.75% |

At six comparisons, the correctly centered estimator has a positive outcome in 70.28% of beneficial fixtures and 20.58% of harmful ones. At 64 comparisons the corresponding probabilities are 98.81% and 0.91%. The fitted center can be tested for variance reduction separately from what the intervention identifies. An independent variance calculation and exact enumeration of the summed scores give the same values. [Reproducible calculation](wide_transfer/disagreement_centering.py)
