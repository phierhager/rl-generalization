# Detect drift using the stopped audit's withdrawal evidence

Shorter independent audits release useful repairs earlier, with fewer observations for calibrating a guard monitor. Using a time-uniform upper bound for the stationary withdrawal rate widens the set of rates the monitor treats as normal. Compare that rule with a test that compares the evidence for a common rate across the complete calibration and monitoring history. [Earlier-release replay](WIDE_TRANSFER_PROTECTED_PREFIX_REPLAY.md)

For counts $s$ events in $n$ trials, let $F(s,n)$ be the ordered Bernoulli likelihood integrated over a $\mathrm{Beta}(1/2,1/2)$ prior. Before each potential boundary, predict under one rate. After the boundary, predict from a new independent draw from the same prior. Schedule boundaries at release and every eight monitor trials. Give start $j$ weight $1/[j(j+1)]$ for $j\ge 1$. The remaining mixture weight predicts one rate over the entire observed history. Divide the mixture likelihood by the maximum likelihood under a single Bernoulli rate.

For every fixed common conditional rate, the full mixture divided by that rate's likelihood is a nonnegative test supermartingale from the start of calibration. Maximizing the denominator gives a pointwise lower statistic. Keeping only started branches with a rising estimated rate lowers it further. The stopping decision can use calibration outcomes, because a mixture boundary is always chosen before its next observation. This controls the probability of ever alarming under the common-rate law. The test evaluates one guard outcome for one fixed policy. [Change evidence](wide_transfer/withdrawal_change_evidence.py) · [Regression cases](wide_transfer/tests/test_withdrawal_change_evidence.py)

Generate matched binary streams using the original measured withdrawal rate as the nominal rate for each audited policy. Draw the change after 20–76 monitor trials and use 0, 8 and 18 percentage-point increases, capped at rate one. Each policy supplies 16 matched streams per increase. All monitors see the same observations and the same length of surveillance. The full-audit monitor uses its original bound, the stopped-audit monitor uses the time-uniform upper bound, and the common-rate test uses the stopped audit's event and trial counts. [Development comparison](wide_transfer/protected_prefix_monitor_development.py)

| Cohort and rise | Full audit bound | Stopped audit bound | Common-rate test after the stopped audit |
| --- | ---: | ---: | ---: |
| Trial allocation, 8 points | 16 / 1,072 | 0 / 1,072 | 33 / 1,072 |
| Trial allocation, 18 points | 570 / 1,072 | 281 / 1,072 | 653 / 1,072 |
| Composed feedback, 8 points | 3 / 1,024 | 0 / 1,024 | 3 / 1,024 |
| Composed feedback, 18 points | 58 / 1,024 | 19 / 1,024 | 65 / 1,024 |

The table counts detection within 128 post-change observations. All three monitors produced zero alarms on the simulated unchanged streams. The common-rate test recovered the loss from shorter calibration in these comparisons, with low detection power remaining under weak rises and in the composed-feedback regimes. [Matched monitor outcomes](wide_transfer/protected-prefix-monitor-development.csv)

## Bound detection power from the observable separation

Fix the true break, the before and after counts, and the two withdrawal rates. A level-0.005 test valid under an unknown common rate must pass its error bound at the common rate formed by pooling the two samples. The most powerful test between that common-rate model and the specified two-rate model sorts pairs of binomial counts by their likelihood ratio and randomizes at the last included pair. Its power upper-bounds any other test of those counts under the stated error limit. This comparison grants the break location and rates and uses both the audit and the pre-change monitor trials.

For example, with 100 pre-change and 128 post-change observations, a rise from 0.40 to 0.48 has at most 8.5% power. A rise from 0.40 to 0.58 has at most 55.2%. For the simulated composed-feedback streams, the mean known-boundary upper bounds were 17.0% for the 8-point rise and 73.2% for the 18-point rise. The trial-allocation streams had mean bounds of 67.3% and 95.8%. Changes in the same measured rate have different detectability when the nominal rate and available calibration evidence differ. Observations that separate the consequential laws more strongly, or additional protected evidence before release, can increase power. [Exact power calculation](wide_transfer/protected_prefix_monitor_development.py)
