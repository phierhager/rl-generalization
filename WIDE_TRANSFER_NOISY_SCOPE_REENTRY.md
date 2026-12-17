# Price noisy scope evidence before resuming a policy

The previous reentry bound assumed one harmless check revealed whether a candidate remained in scope. This population calculation replaces that check with a noisy public receipt. It measures the loss of decision time from gathering enough evidence, the effect of taking a measurement during a reference step, and the risk when the receipt changes under misspecification. [Perfect-check comparison](WIDE_TRANSFER_LOCAL_RESUMPTION_RISK.md)

## Charge statistical and operating risk together

After an unfamiliar reading, suppose the hidden scope stays fixed until the next unfamiliar reading. A harmless protected probe returns a binary receipt. Assume the conditional probability of a positive receipt on every reached out-of-scope history is at most \(p_0\), and choose \(p_1>p_0\) for the in-scope comparison. Multiply the current test value by \(p_1/p_0\) after a positive receipt and by \((1-p_1)/(1-p_0)\) after a negative receipt. Under the scope-loss null, its conditional expected multiplier is at most one. This holds for adaptive probe times with that same conditional bound.

Start at test value one and admit at attempt \(j\) when it crosses \(1/\alpha_j\). The probability of any false scope approval is at most \(\sum_j\alpha_j\). A separate decision quota gives a pathwise \(\delta_{\rm clean}\) bound on loss from in-scope operations. If the probability of ever exposing the policy is at least \(e_0>0\), then

\[
P(\mathrm{harm})\leq\delta_{\rm clean}+\sum_j\alpha_j,\qquad
P(\mathrm{harm}\mid\mathrm{exposed})\leq\delta_{\rm clean}+\frac{\sum_j\alpha_j}{e_0}.
\]

The clean bound can start at the first exposure because the action is chosen before its outcome. Any harm outside scope requires a false approval, so conditioning that event on exposure can amplify the false approval term. The argument requires a conditional receipt bound for the histories on which the agent reenters. A change in the receipt law or an unobserved loss of scope during a familiar segment calls for separate evidence or its own allowance.

## Count the decision time spent resolving risk

An interaction is familiar with probability 90%. The initial scope is valid, and after each unfamiliar reading the hidden scope is redrawn, invalid with probability 25%. A successful exposed decision earns one unit. A loss ends the episode, with hazard 0.03% in scope and 25% outside it. The reference and protected checks earn zero. Set \(\delta_{\rm clean}=2.5\%\) and allocate \(\alpha_j=0.0225/[j(j+1)]\). An initially familiar interaction guarantees exposure, giving \(e_0=0.90\) and a 5% limit conditional on exposure. Permanent retreat stops after the first unfamiliar reading. The scope oracle sees scope immediately and uses the same operating quota.

The fixed check rule tests after four protected interactions. The sequential rule tests after each receipt. A third rule receives a protected receipt with the reference action at an unfamiliar reading. Each such step redraws scope, so the most recent reference receipt carries into the next familiar segment. The reference step consumes its usual interaction. The receipt must satisfy the same bounds on that step. [Population calculation](wide_transfer/noisy_scope_reentry_frontier.py)

| Receipt law | Rule at 64 interactions | Gain retained relative to the scope oracle | Harm among exposed episodes | Mean additional checks |
| --- | --- | ---: | ---: | ---: |
| Separated, 95% vs 10% positive | Fixed four checks | 59.61% | 0.82% | 18.99 |
| Separated | Sequential checks | 70.67% | 1.13% | 25.34 |
| Separated | First receipt on reference | 77.32% | 1.24% | 22.31 |
| Weak, 70% vs 45% positive | Sequential checks | 21.59% | 0.34% | 47.72 |
| Weak | First receipt on reference | 21.82% | 0.34% | 47.61 |
| Identical, 70% in either scope | Sequential checks | 19.87% | 0.30% | 0 |
| Shifted null, 76% instead of 10% | Sequential checks | 65.48% | 42.56% | 15.37 |
| Shifted null | First receipt on reference | 69.90% | 46.53% | 11.81 |

Permanent retreat retained 19.87% of oracle gain. Resuming on the familiar reading alone retained 77.85% and incurred 68.03% harm. In the valid separated case, moving one receipt into the reference step lifted sequential recovery by 6.65 points and saved about three check interactions. Even this case missed 80% oracle recovery. With weak receipts, almost all of the clock went into checks and the gain barely exceeded retreat. The aliased receipts supplied no evidence of scope, so the rule abstained after the unfamiliar reading. The shifted null violates the receipt bound and breaches the harm target.

## Bound the evidence required before the interval ends

Suppose the two scope laws give the same public history outside the protected receipts. For a stopped reentry test with \(N\) checks and approval event \(A\), the relative entropy of the stopped transcript is \(\mathbb E_{\rm clean}[N]\,{\rm kl}(p_1,p_0)\), where \({\rm kl}\) is binary relative entropy. The chain rule adds the information in each receipt that the test chooses to collect. Mapping the transcript to its approval event gives the necessary condition

\[
\mathbb E_{\rm clean}[N]\,{\rm kl}(p_1,p_0)
\ \ge\ {\rm kl}\!\left(P_{\rm clean}(A),P_{\rm dirty}(A)\right).
\]

With a first-attempt false approval limit of 1.125%, a 90% clean approval probability requires at least 1.86 expected checks for the separated receipts and 29.15 for the weak receipts. Starting immediately after an unfamiliar reading, the upcoming run of familiar readings averages nine interactions, including an empty run if the next reading is also unfamiliar. A test collecting receipts only during familiar interactions therefore has at most 40.45% clean approval probability with the weak receipt law on the first attempt. The episode deadline can reduce the available evidence further.

All 72 rows at clocks 16, 32 and 64 agreed within \(10^{-10}\) between an interval-renewal calculation and independent per-interaction probability propagation. [Numerical results](wide_transfer/noisy-scope-reentry-frontier.csv)
