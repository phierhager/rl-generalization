# Query the factors that determine the decision

The interval-search task withholds a target behind noisy comparisons and a fresh random calibration bias. Within one split, let $B$ be the bias and $C=S\oplus B$ be the biased comparison of the target to the midpoint. Under a uniform remaining target and a fair bias, $B$ and $C$ are independent fair bits. A calibration query measures $B$, and a comparison query measures $C$. The correct action depends on $S=B\oplus C$. The calculation below grants the likelihood model and retains the 22-query limit per split. It supplies a planning reference independently of the held-out live learner. [Task and reference policies](WIDE_TRANSFER_PRESSURE_MEMORY_DECISION_REFERENCES.md)

If $p_B$ and $p_C$ are the posteriors for the two bits, the best commitment has conditional success probability

\[
  \tfrac12+\tfrac12\lvert (2p_B-1)(2p_C-1)\rvert.
\]

With one unresolved factor, knowing the other perfectly leaves the decision at chance. The product also gives a quantity for comparing probes across channels. Improving a factor's posterior margin matters only when there is evidence about the other factor. A paired intervention need only resolve the factors used by the commitment rule. It can carry a different cost and information target from fitting the full observation law.

## Expected measurements to reach a target

Calculate a finite-horizon dynamic program on the two signed vote counts. Each step chooses a comparison, a calibration, or a commitment. Price queries in units of correct-split probability, and compare the supporting bound on expected cost with a mixture of the two policies that bracket the target. Match the same cap and target for portfolios that choose both query counts in advance. Conditional on all preceding splits being correct, the remaining target stays uniform in its possible interval. To reach 90% terminal success over four splits, require $0.90^{1/4}$ success per split.

| Query error probabilities | Terminal success target | Fixed queries | Randomized fixed counts | Adaptive expected queries |
| --- | ---: | ---: | ---: | ---: |
| 3.5% and 3.5% | 80% | 16 | 11.52 | 9.88 |
| 3.5% and 3.5% | 90% | 24 | 19.01 | 13.86 |
| 3.5% and 12% | 90% | 32 | 29.40 | 17.81 |
| 10% and 18% | 90% | 56 | 52.05 | 27.39 |

The optimization prices marginal contributions to the final decision while retaining stochastic outcomes and a limited measurement budget. The comparison gives an attainable benchmark under the assumed likelihoods. The measurements are queries inside protected episodes. They do not include the independent release audit, fitting, or paid operating time. [Query budgets](wide_transfer/decision-factor-query-budget.csv) · [Dynamic program](wide_transfer/decision_factor_query_budget.py)

Valid conditional marginal error bounds $e_B$ and $e_C$ also support a weaker terminal certificate that allows arbitrary dependence between the two errors. The parity is wrong when exactly one factor is wrong, so its error is at most $e_B+e_C$. The sum is tight when the two error events are disjoint. Conditional independence would instead subtract $2e_Be_C$. Using the weaker certificate and keeping the nominal query-outcome law for costing, the 90% target takes 13.98 expected queries under two 3.5% channels, 17.85 under 3.5% and 12%, and 27.46 under 10% and 18%. Allowing unknown dependence at commitment adds little to the modeled query cost once both marginal errors are small. The guarantee still needs history-conditional marginal calibration, and the cost forecast still uses the nominal query law. [Dependence sensitivity](wide_transfer/decision-factor-query-budget.csv)

## Which assumptions can be checked before deployment

Two disjoint repeats of the same channel on one unchanged bit disagree with probability $2e(1-e)$ if their errors are independent with rate $e$. An exact binomial test at a 2.5% false-alarm threshold takes 71 such pairs for 95% power against a shift from 3.5% to 12% error. It takes 515 pairs against a shift to 6%. The one-sided false-alarm allocation supports testing the two channels at a combined 5% threshold. Detection power concerns the measurement law. The 5% operating-harm requirement uses a separate outcome test. [Repeat budgets](wide_transfer/decision-factor-repeat-audit.csv)

To see the structural limitation, pair two worlds by keeping $B$ and flipping the latent $C$ in the second world. That world also flips the signal it emits for $C$. Under paired measurement noise, all query reports and repeat disagreements coincide even when the query depends on preceding reports. The correct commitment reverses because it depends on the latent $B\oplus C$. A calibration design consisting only of these reports can verify average disagreement and still leave the physical action orientation unidentified.

In a setting where a wrong commitment causes harm, let $c$ be the probability of committing under this shared evidence. The two unconditional wrong-commitment probabilities sum to $c$. A uniform 5% harm cap across the two worlds requires $c\le 10\%$. At any positive commitment rate one world has at least 50% conditional error. Protected outcome evidence or an independently anchored action direction breaks this symmetry. The distinction explains why learning more observations under the same interventions can improve a fitted predictor while leaving the reliable improvement frontier unchanged.
