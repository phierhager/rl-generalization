# Bound the chance of a worse decision on the same case

A randomized comparison of complete candidate and reference continuations identifies each return distribution. This supplies expected improvement and leaves their joint distribution on the same case unresolved. Two laws can give the same logging and randomized comparison data and disagree about the probability that the candidate would have done worse for a particular case. The distinction matters when the reference has a variable return. The current service studies compare returns with a known reference floor. This calculation covers the separate question of harm relative to an unobserved reference outcome. [Service safety and policy comparisons](PRINCIPLE.md#compare-policies-on-the-trajectory-mass-where-they-differ)

Let $C$ and $B$ be candidate and reference returns on the same case. At a public history shared by the policies, let $F_C$ and $F_B$ be their conditional cumulative distributions. For finite return support, the sharp range for the probability of strict harm is

$$
\max_t [F_C(t)-F_B(t)]_+
\;\le\;
P(C<B)
\;\le\;
1-\max_t [F_B(t)-F_C(t^-)]_+.
$$

The event $C\le t<B$ forces harm, and the event $B\le t\le C$ forces a nonharmful outcome. Their minimum possible masses give the two bounds. To attain either endpoint, order the return support and match probability mass across the qualifying pairs. Possible partners are nested in return order, so the largest threshold deficit is the only remaining unmatched mass. The strict comparison counts ties as nonharmful. Direct enumeration of all return assignments for 1,225 pairs of four-unit marginal distributions reproduced both endpoints. [Exact implementation](wide_transfer/offline_counterfactual_harm_envelope.py)

## Release a continuation under a shared risk budget

At the first shared decision where a policy would deviate, assign the candidate independently within an observed stratum with probability $u_x$. Let $w_x$ be the probability of that stratum, $g_x$ its expected candidate gain and $h_x^+$ its upper harm bound. Episodes without a deviation follow the same policy in both counterfactuals. A bound on same-case harm is $\sum_x w_xu_x h_x^+$. Expected gain is $\sum_x w_xu_xg_x$. With one fixed continuation available per stratum, the best expected gain under the 5% bound releases positive-gain zero-risk continuations and spends the remaining allowance in decreasing order of $g_x/h_x^+$. Those continuations can contain arbitrary long-horizon policies. The argument randomizes once at a shared history, before any actions differ.

The exact fixture leaves 15% of cases unchanged. Another 25% have reference returns 0.30 or 0.70 and candidate returns 0.40 or 0.85, each equiprobable. Pairing both low returns and both high returns exposes no harm. Pairing the low candidate return with the high reference return puts harm on half the cases in that stratum. The same marginals and mean gain support both pairings. In the second comparison a decision-time cue reveals the low and high substrata, with exactly the same pooled return marginals. That cue identifies the direction of the gain there.

| Rule and available evidence | Gain as share of unconstrained improvement | Probability of deviation | Sharp upper harm |
| --- | ---: | ---: | ---: |
| Independent pairing assumption, coarse histories | 92.8% | 60.0% | 10.0% |
| Sharp conditional bounds, coarse histories | 84.8% | 50.0% | 5.0% |
| Sharp conditional bounds, cue available | 98.4% | 75.0% | 5.0% |

The independent-pairing rule spends what appears to be a 5% allowance under its extra joint-outcome assumption. A compatible law doubles that harm. The observed cue permits a wider frontier by constraining the same-case pairing. These are exact partial-identification examples with population marginals. [Reproducible fixture](wide_transfer/offline-counterfactual-harm-envelope.csv)

For finite randomized or supported logging samples, use simultaneous lower and upper confidence bands $L_B$ and $U_C$ in the upper bound by replacing $F_B(t)-F_C(t^-)$ with $L_B(t)-U_C(t^-)$. Simultaneous return-mean bounds and supported stratum probabilities can enter the allocation on the same confidence event. History features and candidate continuations discovered using returns need independent validation or a confidence event uniform over the selection. If the data leave a relevant continuation's return distribution unrestricted, the bound can consume its full probability of release. A fixed model, a support neighborhood, or a causal explanation contributes only through the constraints it justifies on that distribution.

A fitted cutoff can reduce the audit cost. Select $t$ independently of the audit and count the two bad tails $C<t$ and $B>t$. Their summed probabilities upper-bound harm. With zero observations in both bad tails, two independent 146-episode audit samples put their summed upper bound below 5% at 95% simultaneous confidence. Using two-sided uniform Dvoretzky–Kiefer–Wolfowitz bands with the same error allocation would require 3,506 episodes per continuation to reach the same bound in that separated example. With four protected strata sharing the 5% error budget, the corresponding costs are 201 and 4,615 episodes per continuation per stratum. These counts address the tail certificate. A gain certificate still needs an independent or simultaneous bound on expected improvement.
