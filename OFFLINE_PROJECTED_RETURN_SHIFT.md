# Bound the return error of the decision taken after model search

An accurate model on its logs can fail on a selected sequence even if its measured local effects are exactly correct. Let $P$ be the logging law for complete trajectories. Let $Q$ and $B$ be the laws induced by the proposed and reference policies in the same environment. Suppose the relevant likelihood ratios with respect to $P$ exist. In a controlled process with known policies, their values are products of action propensity ratios on the logged public history. Write $W=(dQ-dB)/dP$, and let $e$ be the error in a frozen bounded return forecast. The error in the predicted gain is $\mathbb E_P[We]$.

Suppose validation gives simultaneous bounds $b_j$ on the residual coefficients in resolved orthonormal directions $\phi_j$, and an upper bound $\sigma$ on the root mean square residual in the remaining directions. Writing $\Pi$ for projection onto the resolved span gives

$$
U(Q,B)=\sum_j b_j|\mathbb E_P[W\phi_j]|+\sigma\lVert W-\Pi W\rVert_{L^2(P)}.
$$

The first term follows from the coefficient intervals. The second is Cauchy–Schwarz on the unresolved component. Over a residual ball without payoff constraints, taking the residual opposite the unresolved density direction attains the second term. For a positive predicted gain, a policy with $U/\widehat G<1$ has positive lower gain under the validated bounds. A shared unsupported trajectory mass can be treated through a separate bound on its contribution to the difference. When support is missing and cannot be constrained, the residual bound from the logs supplies no credit for those consequences. [Common-prefix structural bounds](PRINCIPLE.md#coverage-is-directional) · [Paired trajectory evidence](PRINCIPLE.md#compare-policies-on-the-trajectory-mass-where-they-differ)

## An exact finite-horizon example

Consider $H$ binary commands. The reference and logger choose fair independent commands. The proposed policy selects the model's preferred sign independently with probability $(1+s)/2$. The forecast is additive, with predicted gain $0.24s$. The intercept and all single-command effects are given exactly. The root mean square error allowance for higher-order interactions is 1% of the normalized return range. The squared unresolved density norm is $(1+s^2)^H-1-Hs^2$. This follows by expanding the product of the independent command likelihood ratios and removing the constant and degree-one terms. Every trajectory has logging support, and increasing $H$ makes a high-tilt plan concentrate on paths that account for very little validation mass.

The second calculation uses the independently known return range $[0,1]$. Under this symmetric setup, averaging any feasible residual over command permutations preserves the target return and reduces its squared norm. This reduces bounded residual search to $H+1$ counts of favorable signs. A convex dual gives a lower gain bound at every feasible multiplier. Evaluate both bounds on the same grid with spacing 0.005.

| Decisions | Largest tilt with a positive projected bound | Largest tilt certified with bounded payouts | Tilt maximizing the bounded lower gain | Highest bounded lower gain |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1.000 | 1.000 | 1.000 | 20.68% |
| 8 | 1.000 | 1.000 | 0.750 | 12.52% |
| 16 | 0.640 | 0.665 | 0.430 | 6.99% |
| 32 | 0.390 | 0.410 | 0.260 | 4.03% |
| 64 | 0.240 | 0.250 | 0.155 | 2.30% |

At sixteen decisions, the fully optimized plan predicts 24 points of gain. A bounded alternative payoff law agrees with every additive effect, changes the logger's root mean square return by only 0.289%, and gives that plan zero return, a 50-point loss relative to the reference. Construct it by projecting the indicator of the one greedy sequence off the intercept and single-command effects, then scaling its residual until the greedy return reaches zero. The projected bound certifies smaller tilts from the same evidence. [Deterministic comparisons](wide_transfer/projected-return-shift.csv) · [Calculation and bounded alternative](wide_transfer/projected_return_shift.py)

With noisy payouts, held-out squared prediction error upper-bounds squared conditional-mean error because it includes payout variance. In a new study, frozen candidates and separate validation could measure this error budget, test whether it orders actual baseline-relative failures across search budgets, and compare its predicted frontier with observed whole-policy returns. A harm certificate can apply the same contrast to a separately defined binary loss outcome and use its own validated residual bounds.

## Calculate the confidence set from validation data

For a known finite logging law, the prototype orthonormalizes the supplied features under that law. On independent validation trajectories, it forms simultaneous bounded-mean intervals for each residual coefficient and an upper bound on total squared residual. Subtracting the sum of the squared minimum coefficient magnitudes gives an upper bound on the remaining mean square. The confidence event holds for the residual as a whole. It therefore supports searching over candidate trajectory laws after the evidence has been collected, provided the forecast and feature basis were fixed beforehand. The current implementation takes known trajectory probabilities as inputs.

In a verification case with 4,096 validation returns, two policies share the same unlogged trajectory on 20% of resets. Their supported differences give true gain 0.48 and a 95% interval from 0.4402 to 0.5198. Two policies taking opposing completely unlogged trajectories produce the entire interval from −1 to +1. When a candidate and reference assign the same mass to an unlogged trajectory, its unknown payout cancels. The remaining signed unlogged mass is bounded using the independently known payoff range. [Prototype](wide_transfer/projected_trajectory_certificate.py)

## Estimate the relevant direction without the full logging law

When logged action propensities identify both ratios, a frozen candidate can be checked without enumerating trajectory probabilities. Pick a linear approximation $C=\sum_j c_j\phi_j$ to the signed ratio on separate development evidence. Then the actual gain is the sum of $\mathbb E_P[W\widehat f]$, $\mathbb E_P[Ce]$, and a remainder bounded by $\lVert W-C\rVert_{L^2(P)}\lVert e\rVert_{L^2(P)}$. Independent validation bounds the first two means and the two norms. It uses known ranges for the forecast, payoff, weights and features. This certificate uses the forecast averaged over actual trajectory laws. A simulated mean from a learned transition model needs its own validation before it can substitute for that term.

On an 8,192-return stochastic fixture, the actual gain was 0.30. Matching the observable signed direction gave a 95% interval from 0.2355 to 0.3763. The unprojected residual interval was −0.3281 to 0.6391. The prototype evaluates a frozen candidate. A prespecified bank can divide its error allowance across all candidate-specific sensitivity checks before choosing among them. [Validation prototype](wide_transfer/logged_projection_certificate.py)
