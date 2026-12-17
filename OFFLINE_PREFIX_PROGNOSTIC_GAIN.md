# Reuse an early score when policy changes alter the score itself

Compare a candidate with a reference using independent protected rollout pairs. Let $D$ be the terminal payoff difference and let $Z$ be the difference of a frozen bounded prediction computed from an early public report. If the candidate affects that report, subtracting $Z$ can change the sign of the estimated gain. Complete rollouts can estimate $E[D-Z]$. Short protected rollouts can recover the missing $E[Z]$ if they induce the same early-report distribution as their corresponding complete rollouts under each policy. The correction identifies the original gain by $E[D]=E[D-Z]+E[Z]$. It holds for any frozen bounded prediction under the two matched prefix laws. [Implementation](wide_transfer/prefix_prognostic_gain_development.py)

For independent estimates with pair costs $c_f,c_p$ and variances $v_r,v_z$, the minimum variance at a continuous total budget $B$ is

$$
\frac{(\sqrt{c_f v_r}+\sqrt{c_p v_z})^2}{B}.
$$

The direct estimator has variance $c_f \operatorname{Var}(D)/B$. Even when the report predicts the return well, an expensive prefix or a noisy correction can make the direct estimator preferable. This allocation calculation concerns point precision. Small-sample certification also depends on the ranges and error allocations used in the confidence bounds.

## A reported change can reverse an apparent gain

Use six controlled laws with a bounded early report and stochastic terminal return. In the negative-gain law the true candidate contrast is −3.60 points. The candidate also changes the surrogate report contrast by −8.80 points, so subtracting it alone gives an apparent gain of +5.20 points. The invalid-prefix control interchanges the two report distributions in shortened trials, keeping the pooled report frequency identical to the complete experiment. Check whether holding the two policy-specific prefix laws current protects the returned bound.

Compare complete returns, subtracting the frozen report without correction, estimating the missing report contrast from shortened trials, and using that correction only with verified prefix scope. The method that can use prefixes chooses an allocation from a small independent variance pilot and charges those trials to its original budget. The corrected method uses simultaneous empirical Bernstein lower bounds on the two terms. Evaluate 4,096 simulated audits per condition at four budgets and with three prefix charges. The checked arm receives the prefix validity flag in this fixture. [All matched-budget records](wide_transfer/prefix-prognostic-gain-development.csv)

| Early report law, 24 interactions per prefix pair | Full-pair budget | Complete returns give a positive lower bound | Subtraction alone | Correction without checking the prefix | Checked correction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stable report, +5.00 points | 512 | 4.96% | 1.12% | 3.86% | 3.86% |
| Valid policy-dependent report, +5.30 points | 512 | 7.37% | 100.00% | 6.30% | 6.30% |
| Valid report, true gain −3.60 points | 2,048 | 0.00% | 100.00% | 0.00% | 0.00% |
| Prefix changes policy-specific reports, true gain −3.60 points | 8,192 | 0.00% | 100.00% | 23.54% | 0.00% |

With 24-interaction prefixes and the largest budget, the checked estimator used the correction in about a quarter of the favorable stable and policy-dependent cases. It reduced RMSE from 0.382 to 0.344 points and from 0.380 to 0.343 points, respectively. The checked correction did not consistently improve positive-certificate power at the tested budgets. None of its simulated negative-gain cases yielded a positive certificate. The lowest observed coverage across its cells and the full-return comparator was 99.83%. This measures inference about expected gain in controlled laws. Operational harm and the validity of the protected prefix scope must be established by the deployment study. All 288 records reproduced byte for byte. [Complete study grid](wide_transfer/prefix-prognostic-gain-development.csv)

## Use one positive-gain test for the two pieces of evidence

Build an independent group of evidence from one complete pair and $k$ shorter pairs. Subtract the report contrast from the complete return difference, then add the average of the $k$ independent early-report contrasts. Under matched prefix laws for each policy, each such score has conditional expectation equal to the full policy gain. With a known lower bound $-M$, the factor $1+\lambda Z/M$ is nonnegative for $\lambda\in[0,1)$ and has conditional expectation at most one under the null of nonpositive gain. A mixture of products over independent groups supplies a 5% test. Unlike summing two separate lower bounds, the test uses the variance of the combined score directly. The complete-return comparator uses the same form of test at its own outcome range. [Implementation](wide_transfer/paired_prefix_gain_development.py)

Use a separate, charged pilot to choose from zero, one, three, seven and fifteen shortened pairs per complete pair. Keep the cheaper evidence only when a verified prefix law applies. On fresh simulated audits, use the original six report laws, two smaller positive gains and two zero-gain controls. Keep the four rollout budgets, three shorter-pair costs and 4,096 replications per condition. A full pair costs 304 interactions.

| Law with short pairs costing 24 interactions | Full-pair-equivalent budget | Complete-return test | Checked combined test |
| --- | ---: | ---: | ---: |
| Stable report, +5.00 points | 256 | 30.54% | 17.55% |
| Stable report, +5.00 points | 512 | 62.70% | 98.41% |
| Policy-dependent report, +5.30 points | 512 | 72.56% | 99.32% |
| Policy-dependent report, +2.50 points | 512 | 10.11% | 19.38% |
| Policy-dependent report, +2.50 points | 2,048 | 54.05% | 99.61% |

The stable-report procedure at the 512-pair budget used a mean of 335.79 complete pairs and 1,981.28 early-report pairs after the pilot. The smallest budgets still favored complete returns. All measured zero-gain false certificate rates for the two valid methods were at most 0.42%. If the truncated protocol interchanged the report distributions conditional on policy, the unchecked combined test issued a positive certificate on 99.54% of the negative-gain runs at the 512-pair budget. The checked procedure used complete returns and issued none. Faster estimation amplified the effect of an invalid prefix law. All 360 records independently reproduced. The gain test assumes the prefix law has been verified and leaves operational harm to a separate audit. [Complete packet comparison](wide_transfer/paired-prefix-gain-development.csv)

## Share a report taken before the policies diverge

If the two policies take the same actions until an early public report \(X\), one authenticated short reset can evaluate both policy forecasts on that report. The short score \(Z^\star=m_\pi(X)-m_b(X)\) has the same mean as the forecast difference \(Z\) on two independently reset complete trajectories. Their variances can differ because the two forecasts on the shared report can be correlated. The combined estimator may subtract \(\lambda Z\) on complete pairs and restore \(\lambda Z^\star\) using the short resets.

At fixed total cost, optimizing the number of complete and short samples gives an objective proportional to

$$
\sqrt{V_D-2\lambda\operatorname{Cov}(D,Z)+\lambda^2 V_Z}
+|\lambda|\sqrt{\frac{c_p}{c_f}V_{Z^\star}}.
$$

For positive direct variance, convexity and the derivative at zero show that some adjustment can reduce the variance per interaction exactly when

$$
\frac{|\operatorname{Cov}(D,Z)|}{\sqrt{V_D}}
>
\sqrt{\frac{c_p}{c_f}V_{Z^\star}}.
$$

Here \(c_f\) is the cost of an independent complete pair. A shared short report costs one protected reset. Independently gathering short reports for each policy costs two and replaces \(V_{Z^\star}\) with the sum of the marginal forecast variances. This comparison concerns estimation variance with truthful short-report transport. Valid gain tests also account for the range and cost of any pilot fitted before the comparison. [Estimator and scale selection](wide_transfer/common_prefix_report_development.py)

Use fresh disclosed draws 2310570–2310577 across eight laws in Bloom, Solitaire, dictionary compression and Oh Hell. Fix the candidate and reference from the usual 32 protected fitting episodes. The surrogate estimates one block's return from the first public context and the policy's planned program, and fills the other blocks with the policy's pooled forecast. Collect 48 full and short samples to choose the scale and 80 separate samples to measure the variance tradeoff. Each history also verifies the short observation and action prefix against eight matching complete resets per policy. The matched check ends before the first commitment. The variance calculation compares independent complete resets in all arms.

The shared report cost 8.00 interactions on average, compared with 16.00 for two independent reports and 302 for a complete pair. The selected scale reduced the held-back variance per interaction in 36 of 64 histories with a shared report and four of 64 with separate reports. The average variance ratio was 0.996 for sharing and 1.006 for separate reports. The nominally strongest family was Solitaire, with an average shared-report ratio of 0.965. Bloom's corresponding ratio was 1.024. The first opening context predicted too little terminal variation to reproduce the large efficiency gain of the controlled fixture. All 1,024 matched prefix checks passed and all 128 records independently reproduced. [Complete variance results](wide_transfer/common-prefix-report-development.csv)

## Estimate the common part of the return forecast

The policies see the same distribution of public openings before they can act differently. A single forecast \(m\) therefore gives a control variate \(C=m(X_\pi)-m(X_b)\) with mean zero. Its scale and the forecast can be fitted on a separate pilot, and collecting \(C\) uses the openings of episodes already counted in the full-pair budget. Policy-specific forecasts instead give the contrast \(\delta=m_\pi-m_b\). The expected contrast on a shared short episode equals the expected value of \(Z=[\delta(X_\pi)+\delta(X_b)]/2\) on complete pairs. Under the checked prefix law, the adjusted gain is

$$
\mathbb{E}[D-\lambda C-\beta Z]+\beta\mathbb{E}[\delta(X)].
$$

On fresh disclosed draws 2310580–2310587, keep the four families, eight laws and source and comparison budgets fixed. Use the 48-episode pilot to shrink each opening's forecast toward the forecast from source episodes, then average the two fits to obtain \(m\). Fit adjustment weights on the same pilot and measure variance per interaction on 80 independent full and short samples per history. For scale selection with two predictors, first estimate the univariate projection of \(Z\) on \(C\), then estimate the cost-adjusted contrast scale on residuals. [Forecast fitting and fixed comparison](wide_transfer/separated_prefix_forecast_development.py)

| Adjustment | Mean variance ratio | Histories with a reduction |
| --- | ---: | ---: |
| Original scalar shared report | 1.000 | 32/64 |
| Frozen common forecast | 0.999 | 34/64 |
| Calibrated common forecast | 0.946 | 46/64 |
| Calibrated common forecast and policy contrast | 1.065 | 22/64 |

The calibrated common forecast reduced estimated variance per interaction by 5.4% on average, with family-average reductions between 2.7% and 7.1%. Adding a separately estimated policy contrast increased variance in every family. This comparison measures variance after the same fitting and pilot costs in each arm. It provides no certification-power or harm estimate. All 1,024 matched prefix checks passed and all 256 records reproduced exactly. [Complete variance results](wide_transfer/separated-prefix-forecast-development.csv)

## Pair different resets by a common opening group

After a complete candidate episode with opening group \(G\), keep resetting the reference in the same ordinary law until its public opening belongs to \(G\). Retreat before either policy's first commitment on rejected reference resets. Because both policies share the opening law, the accepted reference has the correct marginal return distribution. Within a group the two complete returns are independent. With \(\mu_\pi(g)\) and \(\mu_b(g)\) their group-specific means, the variance of the paired difference is

$$
V_{\mathrm{matched}}=V_{\mathrm{independent}}-2\operatorname{Cov}\bigl(\mu_\pi(G),\mu_b(G)\bigr).
$$

For each target group \(g\) with probability \(p_g>0\), the expected number of rejected prefixes is \((1-p_g)/p_g\). Averaging their costs over the target group gives \((K-1)c_p\) for \(K\) groups and marginal average short-reset cost \(c_p\). The formula allows the missed resets to have different costs by group. With mean complete-pair cost \(c_f\), matching improves variance per interaction when

$$
\left(1+\frac{(K-1)c_p}{c_f}\right)
\left(1-\frac{2\operatorname{Cov}(\mu_\pi(G),\mu_b(G))}{V_{\mathrm{independent}}}\right)<1.
$$

This pairing uses independent resets and keeps the original bounded score \(Y_\pi-Y_b\in[-1,1]\). In a fixed law, complete pairs are independent conditional on the frozen group rule. The gain test multiplies \(1+\eta(Y_\pi-Y_b)\) for several fixed stakes \(\eta\in[0,1)\) and averages the products. Their expected next factors are at most one under a nonpositive mean gain. A clock that cuts off an unfinished pair only observes a prefix of this test and keeps the anytime bound. All rejected prefixes use the protected interaction budget. [Matching and gain test](wide_transfer/protected_restart_matching_development.py)

Use fresh disclosed draws 2310600–2310611 in the same eight laws. Fit the shared forecast on the same 32 source episodes and 48 pilot pairs. Split its ordered opening scores into either two or four equal-size groups of contexts. Compare with independent complete pairs that either set aside the calibration pilot or count its returns toward the same gain test. Both policies are fixed before the pilot. A second, exact-zero gain comparison uses the reference as both policies and independent pilot and test resets. All arms use the same total interaction clocks.

| Pairing rule | Mean cost per comparison pair | Variance per interaction versus independent, same pilot | Gain crossings by 8,192 more interactions | By 16,384 | By 32,768 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent, set aside pilot | 302.0 | 1.000 | 2/96 | 10/96 | 14/96 |
| Match two groups | 309.9 | 1.017 | 1/96 | 7/96 | 14/96 |
| Match four groups | 325.6 | 1.029 | 1/96 | 8/96 | 14/96 |
| Independent, count pilot | 302.0 | — | 13/96 | 16/96 | 19/96 |

The clocks start after 4,832 source interactions and 14,496 pilot interactions. The variance ratios use the first 64 fresh pairs in each history. Both group sizes reduced raw variance on average, but their restart costs erased the savings across the four families. Counting the pilot in the independent gain test yielded the most crossings at all three clocks. In the exact-zero check the final counts were 1, 0, 0 and 3, respectively, out of 96 histories. All 768 records reproduced exactly. [Complete matched reset comparison](wide_transfer/protected-restart-matching-development.csv)
