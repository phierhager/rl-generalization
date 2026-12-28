# Plan conditional safety precision from independent exposure

The contextual-delay assessment had 512 assigned draws in each adverse pigment law and only 173 and 175 exposed service histories. One operating raw loss gave a 6.99% simultaneous upper bound in the first law. Zero operating raw losses gave a 5.50% upper bound in the second. Conditional safety evidence depends on the number of exposed independent histories and the underlying conditional hazard. [Verified panel](WIDE_TRANSFER_CONTEXTUAL_DELAY_TRANSFER_EXTERNAL_RESULTS.md)

Let each independent assigned history have probability $\mu$ of entering the exposure set. Record that eligibility when the first operating request begins. If the true conditional operating-harm probability is $r$, the harm indicators for exposed histories have Bernoulli law with probability $r$. A prospective fixed-quota design uses the first $m$ exposed histories under a cap of $N$ assigned histories. The stopping decision uses exposure eligibility. Once the quota is met, compare the observed operating losses with the prespecified binomial cutoff $k(m)$, the largest integer whose lower-tail probability at 5% harm is within the error allocation. The probability of meeting the quota and clearing the bound is exactly

$$
P\{\operatorname{Bin}(N,\mu)\ge m\}
\cdot P\{\operatorname{Bin}(m,r)\le k(m)\}.
$$

For a fixed $N$ design that includes all exposed histories, average the second factor over the realized exposure count with weights $\operatorname{Bin}(N,\mu)$. Sample-size design uses planning values for $\mu$ and $r$. Neither value enters the confidence calculation after data are collected.

| Assigned-history cap | Fixed sample clears 5% | Selected prospective quota | Quota clears 5% | Mean assigned histories under quota |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 1.3% | 194 | 1.3% | 510.8 |
| 1,024 | 57.6% | 329 | 56.8% | 939.6 |
| 1,536 | 93.4% | 503 | 90.3% | 1,436.5 |
| 2,048 | 99.5% | 659 | 98.9% | 1,882.8 |

This example assumes 35% exposure and 1% conditional harm and uses the previous one-sided error allocation of 0.00005. Larger evaluation cohorts improve conditional precision without giving any learner more experience per run. Evaluate unconditional operating harm on the whole assigned cohort. Exposure eligibility can vary by method, so a conditional comparison keeps its own denominator. [Exact calculations and sensitivity](wide_transfer/conditional-exposure-power.csv) · [Implementation](wide_transfer/conditional_exposure_power.py)
