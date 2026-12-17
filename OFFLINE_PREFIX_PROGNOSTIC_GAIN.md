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
