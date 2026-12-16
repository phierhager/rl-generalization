# Measure which terminal return directions the logger identifies

The additive reward model uses the average of public state features and centered state–command features along a complete trajectory. Let $X$ contain these summaries for the fitting and validation episodes, centered at their pooled mean. Let $d$ be an independently assessed candidate's mean summary minus that same mean. In a linear reward model with an intercept, every logged episode's prediction is invariant to adding any coefficient perturbation in $\ker X$ and adjusting the intercept. The candidate's mean prediction changes by the inner product of that perturbation with $d$. For an $\ell_2$ perturbation budget $r$, the largest possible change in the unclipped mean is

\[
r\lVert P_{\ker X}d\rVert_2.
\]

The norm is a property of the evidence and the occupied trajectory features. It can stay large even when the validation error is small. Setting it to zero only identifies the contrast inside the supplied feature model and for the specified candidate occupancy. An offline decision maker would also need evidence identifying the occupancy and excluding structural alternatives outside those features. [Offline indistinguishability bound](OFFLINE_REVIEW_BEFORE_EXPOSURE.md)

## Fit two agreeing models and test a small protected review

For each condition, take eight fresh draws, 2308340–2308347. Discover the same public features from 24 or 48 randomized protected resets, then fit the additive local reward. Hold out 16 extra randomized resets. Construct two alternatives by adding or subtracting a perturbation of size $\lVert\widehat w\rVert_2$ in the unobserved component of the candidate's direction. The alternatives preserve every fitting and validation prediction to within $3.4\times10^{-15}$. Report their clipped predicted oracle gain on the 24 independent candidate assessment paths. The radius is a diagnostic choice. The resulting interval witnesses model ambiguity within this finite design. [Implementation](wide_transfer/terminal_reward_direction_development.py)

Compare two additional reviews on the same four protected reset contexts. Run either the frozen candidate or the randomized behavior. Add those feature summaries to $X$ and measure the reduction in the unobserved component for the independent assessment paths. The assessment traces determine the direction only for evaluation. The protected review policies are chosen without those traces or their payouts. The two review arms cost exactly the same number of interactions.

| Disclosed law, 48 fitting resets | Mean span between agreeing predictions | Direction resolved by four random resets | Direction resolved by four candidate resets |
| --- | ---: | ---: | ---: |
| Freeze–thaw dynamics | 38.41 points | 7.40% | 82.52% |
| Freeze–thaw objective | 31.13 points | 7.10% | 80.76% |
| Delta-sigma dynamics | 29.34 points | 5.86% | 80.54% |
| Delta-sigma objective | 32.26 points | 5.97% | 87.93% |
| Conveyor dynamics | 39.18 points | 4.61% | 74.86% |
| Conveyor objective | 37.26 points | 6.44% | 72.73% |
| Fermenter dynamics | 55.21 points | 5.99% | 85.10% |
| Fermenter objective | 63.69 points | 3.30% | 93.84% |

All 128 records reproduced exactly. Across both fitting budgets, the two agreeing predictions straddled 80% of oracle gain in 106 records. The frozen policy achieved that target in 36 records. Candidate-specific review reduced the unidentified direction more than an equal random review in every record, by 83.23% on average compared with 6.16%. Four protected trials establish this geometric reduction for the enrolled features. They provide much less evidence about the population return or rare harm. Those deployment questions still require independent outcome checks and safety scope for the review itself. [Matched records](wide_transfer/terminal-reward-direction-development.csv)
