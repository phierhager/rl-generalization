# Estimate policy gain when the terminal return separates into decision blocks

Consider a complete trajectory with randomized program choices in several decision blocks. Let $w_i^\pi$ be the likelihood ratio for replacing the logger's choice in block $i$ with the candidate's choice. Condition on the public contexts and assume that the logger assigns block programs independently given those contexts. The full trajectory ratio multiplies all block ratios. Its centered expansion is

\[
\prod_i w_i^\pi - 1 = \sum_{S\ne\emptyset}\prod_{i\in S}(w_i^\pi-1).
\]

When expected terminal payout is a sum of block-level terms, multiplying the payout by a centered product involving two or more blocks has expectation zero. The sum of single-block ratios therefore recovers the complete-policy gain against the logger. Subtract the corresponding estimate for the reference policy to estimate baseline-relative gain. If the payoff also contains terms involving adjacent pairs, add the centered product for each adjacent pair. This identity depends on which block choices can influence the payoff and on the contexts being unaffected by the logged choices. Sequential dependence outside that structure requires separate evidence. [Implementation](wide_transfer/terminal_program_factorization_development.py)

On eight disclosed laws in four irreversible mechanisms, grant the known public decision blocks. Fit and freeze a candidate and a reference from the same three-program bank. Then independently randomize each block among the three programs. Use 12 fresh draws per law, 2310000–2310011. Compare whole-trajectory importance weighting, individual block corrections, and individual corrections with adjacent-pair terms. The synthetic dependent payoff averages the native normalized payoff and the share of adjacent blocks that selected the same program. Its true baseline-relative gain follows from exact program returns and the induced program frequencies. [Protected logging and exact reference values](wide_transfer/terminal-program-factorization-development.csv)

| Payoff structure, 256 logging resets | Mean true gain | Whole-trajectory RMSE | Individual-block RMSE | Adjacent-pair RMSE | Individual-block mean bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent block payoffs | +0.94 points | 33.60 points | 3.30 points | 5.62 points | +0.44 points |
| Payoff includes adjacent agreement | −12.72 points | 43.69 points | 17.25 points | 5.45 points | +13.23 points |

In 67 of 96 draw-law combinations, no logged episode matched every candidate choice in all six blocks, even with 256 resets. The individual correction estimated gain accurately when the payoff separated. With the adjacent interaction it estimated a positive mean gain of 0.51 points while the true mean gain was negative. The adjacent correction had +0.76 points of mean bias and recovered the sign in all 96 interacting cases at the largest budget. The same correction added variance when the simpler structure held. Estimating departures from the logger at the level of justified interactions can preserve evidence that complete-trajectory weighting discards. All 2,304 estimator records reproduced exactly. [Complete estimator records](wide_transfer/terminal-program-factorization-development.csv)

## Testing the interaction with protected resets

On 96 fresh draw-law combinations, 2310060–2310071, apply the candidate independently to the even and odd blocks. Compare all four resulting policies in protected complete rollouts. Adding both joint-policy returns and subtracting the two mixed-policy returns cancels additive block terms at matched public context sequences. Compare this contrast with the same four policies on independent reset sequences at equal interaction cost. Flag estimates with absolute magnitude above five oracle-gain points as a development diagnostic. [Implementation](wide_transfer/terminal_interaction_review_development.py)

| Contexts across the four policies | Resets per policy | Additive false flags, of 96 | Material adjacent interactions found, of 46 | Adjacent interaction RMSE |
| --- | ---: | ---: | ---: | ---: |
| Independent | 8 | 54 | 35 | 9.09 points |
| Matched | 8 | 0 | 40 | 4.07 points |
| Independent | 32 | 27 | 38 | 3.57 points |
| Matched | 32 | 0 | 43 | 2.13 points |

At eight resets per policy the matched design flagged one of the 50 adjacent-interaction cases below the materiality threshold. The review spent 4,832 interactions across the four policies, in addition to the protected candidate fit. The payoff perturbation was synthetic and the benchmark provided an exogenous context sequence that could be repeated across policies. A live system with only independent resets would need its own precision estimate. Dependence that cancels in this policy contrast can still affect other policy changes. These results measure falsification against a particular consequential interaction. All 1,152 records reproduced exactly. [Complete review records](wide_transfer/terminal-interaction-review-development.csv)

## Independent resets with a frozen payoff forecast

An additive, context-conditioned forecast fit on the earlier protected source episodes gives a possible variance adjustment. Subtract the forecast from each return using the contexts observed in that reset and the choices made by the assigned policy. The expected four-policy contrast of the forecasts is zero whenever the contexts have the same distribution under all four assignments. This cancellation leaves the expected interaction unchanged with any frozen additive forecast. It also holds on each exactly matched context sequence. [Adjustment implementation](wide_transfer/terminal_interaction_adjustment_development.py)

On another 96 draw-law combinations, 2310120–2310131, subtracting half the forecast gave no consistent improvement with independent resets. At eight resets per policy, it left the 62 of 96 additive false flags unchanged. With 32 resets per policy, interacting-payoff RMSE was 4.06 points with the half adjustment and 4.07 points without it. The additive false flags increased from 26 to 30. The full adjustment raised eight-reset additive RMSE from 10.45 to 10.75 points. Matched-context tests again had no additive false flags, and the adjustment cancelled there as specified. The candidate-selection fit provided little information about the outcome variation that this particular review needed to remove. All 3,456 records reproduced byte for byte. [Matched-budget records](wide_transfer/terminal-interaction-adjustment-development.csv)
