# Forecast how much a complete-program search can discover

In a stable law, let $p_x$ be the start probability of public context $x$ and let $q_x(y)$ be the probability that a randomized complete program in $x$ earns at least $y$ normalized gain. On $n$ independent randomized trials, the probability of seeing at least one such program is $1-(1-p_xq_x(y))^n$. A context-conditioned policy that replays the best observed program then has expected gain

$$
\sum_x p_x \int_0^1 \left[1-(1-p_xq_x(y))^n\right]dy.
$$

The calculation assumes deterministic returns given the public start context and program, and stable programs and reset probabilities across discovery and evaluation. Integrating the full tail accounts for how often fitting reaches a context and how often its reachable programs earn large improvement. [Exact enumeration](wide_transfer/commitment_slot_return_density.py)

On six disclosed native, continuous and irreversible tasks in three fixed laws each, enumerate 729 programs per start context. The 48-trial prediction matched all 18 empirical cell classifications at 80% gain, with ten passes and mean absolute error of 1.18 percentage points. The 96-trial comparison matched all 18 classifications with eleven passes and 0.64-point mean absolute error. In stationary Shogi, 1.89% of programs reached 80%, compared with 21.78% in reaction-wheel attitude control. At the same 48-trial budget the corresponding forecasts were 61.17% and 83.98%. The sampled means were 62.87% and 82.47%. [Exact support and gain table](wide_transfer/commitment-slot-return-density.csv)

With $M$ offline trials and $K$ logged trajectories that meet a context and gain threshold, the fraction of size-$n$ subsets with such a trajectory is $1-\binom{M-K}{n}/\binom{M}{n}$ for $M\ge n$. Averaging over all subsets gives an unbiased estimate of the hit probability under the logging design. Integrate the empirical return thresholds with the known reset weights. Compare it with substituting $K/M$ into the exact formula and with a lower bound from simultaneous binomial limits over the context and gain grid. [Sample-based forecast](wide_transfer/commitment_slot_empirical_forecast.py)

| Offline paths for forecasting 48 trials | Without-replacement mean absolute error | Above-threshold detection | False pass among below-threshold laws |
| ---: | ---: | ---: | ---: |
| 48 | 3.73 points | 89.18% | 4.39% |
| 96 | 2.26 points | 96.91% | 2.25% |
| 192 | 1.52 points | 99.49% | 0.93% |
| 384 | 1.05 points | 100.00% | 0.20% |

The table classifies whether the true expected gain reaches 80%, using 256 new offline cohorts in each of 18 disclosed conditions. The plug-in method averaged 6.80 points below the true forecast at 48 offline paths and passed 43.28% of the truly above-threshold cases. The simultaneous 95% lower bound passed no positive cases through 768 paths and 9.34% at 1,536. Point forecasting and a high-confidence qualification decision require different amounts of data. The bound concerns the expected proposal gain. Actual operation still requires evidence about harm, stability and noisy terminal responses. [Matched forecast results](wide_transfer/commitment-slot-empirical-forecast-summary.csv)

The 72 exact forecast rows and 32,256 offline forecast rows independently reproduced byte for byte. Raw SHA-256 digests are `3a7e40051a6dddd0c6477408d17c50919ee6ee69a04f983fec9298955e6ab673` and `3d9dcf14a03e2eda56c17b60169e9e39f2765daf0f931bda139f2f84f4b50471`. The disclosed fixed-law assessment used 12 separate matched draws per condition and 24 independent resets per candidate policy. [Protected discovery implementation](wide_transfer/public_commitment_slot_development.py)
