# How rare deployment limits conditional harm evidence

In the verified cutting-stock study, five conditions exposed a learned controller on one to five of 512 independent draws. All had zero observed raw operating losses. The conditional harm gate still failed. The unadjusted question of whether any loss occurred and the registered upper bound on harm given deployment use different denominators. [Verified cells and failed gates](WIDE_TRANSFER_CONTEXTUAL_PORTFOLIO_TRANSFER_EXTERNAL_RESULTS.md)

With zero losses in $e$ independent exposed draws, the exact one-sided upper bound is $1-\alpha^{1/e}$. At the registered tail allocation of $0.00005$, reaching an upper bound of 5% requires at least 194 exposures. With a frozen learner and an independent draw-level exposure probability $p$, the number of eligible exposures among $n$ draws has distribution $\operatorname{Binomial}(n,p)$. [Calculation](wide_transfer/exposed_draw_budget.py) · [Full grid](wide_transfer/exposed-draw-budget.csv)

| Assumed exposure probability | Mean draws to reach 194 exposures | Draws for a 95% chance of 194 exposures |
| --- | ---: | ---: |
| 50% | 388 | 421 |
| 25% | 776 | 857 |
| 10% | 1,940 | 2,163 |
| 5 / 512 | 19,866 | 22,257 |
| 2 / 512 | 49,664 | 55,659 |
| 1 / 512 | 99,328 | 111,330 |

The last three rows use the observed exposure rates as fixed inputs. A prospective exposure study could precommit a fixed number of independent exposed draws and keep its original matched cohort for gain and unconditional harm. Repeating multiple episodes of one fitted policy estimates its operating risk. Independent draws of the training and deployment procedure estimate risk across fitted policies.
