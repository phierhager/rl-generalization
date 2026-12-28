# Use protected contrast residuals to choose what evidence to collect

The direction-weighted linear precision forecast preferred more terminal fitting in every disclosed packet draw, although direct local comparisons had higher paired gain on average there. A precision estimate within the fitted model can favor extra samples even when the model's predicted contrasts are systematically wrong. Test whether three independent policy pairs supply a useful decision-specific model check before choosing the next 24 protected resets. [Directional precision diagnostic](OFFLINE_DIRECTIONAL_EVIDENCE_ALLOCATION.md)

After the shared 24 training resets, use the original shortlist's first local change. Check three new complete episodes of the short-fit incumbent and three of the changed policy. Forecast each complete return by summing the fitted action features along its observed history and centering on the initial fitting sample. Compute the observed policy lift and subtract the fitted difference between the two groups. The primary rule selects direct comparisons when both the observed lift and the resulting positive residual reach five points of available oracle gain. A control uses the observed lift alone. Both subsequent evidence strategies use their original 24-reset allowance and fresh protected streams. The six prefix episodes supply the selector evidence only. The final scored policies use independent episodes.

Use draw 2280799 for engineering and fresh draws 2280800–2280815 for the five ordinary laws of packet triage, load dispatch and censored forecasting. Require at least a one-point reduction in mean selection regret over the stronger fixed strategy, smaller regret than using observed lift alone, and within-five-point mean gain preservation in each family against the stronger fixed strategy. Report the direction of selection, signed forecast accuracy by family, and the cost of the six extra checks. A detected residual measures the failure of the fitted return contrast on these protected histories. Independent deployment checks remain necessary to establish positive gain and bounded harm. [Implementation](wide_transfer/counterfactual_residual_allocation.py)

## Results

The residual rule reduced mean selection regret from 2.046 to 1.136 points against the stronger fixed strategy, missing its one-point improvement threshold by 0.09 points. The observed-lift rule reached 1.150 points. The two rules made the same choice on 239 of 240 pairs. The preservation and observed-lift comparison criteria passed at the point estimate. [Matched observations](wide_transfer/counterfactual-residual-allocation-dev.csv)

| Disclosed family | Fixed terminal regret | Observed-lift regret | Residual rule regret | Direct choices by the residual rule |
| --- | ---: | ---: | ---: | ---: |
| Load dispatch | 0.12 points | 0.21 points | 0.17 points | 1 of 80 |
| Censored forecast | 0.46 points | 0.67 points | 0.67 points | 3 of 80 |
| Packet triage | 5.56 points | 2.56 points | 2.56 points | 29 of 80 |

The observed prefix lift agreed in sign with the independently assessed advantage of direct comparisons in 55.00% of pairs. The model residual reached 55.83%. The corresponding correlations with the assessed advantage were 0.181 and 0.208. The six checks averaged 846 interactions. A follow-up recycles the prefix inside the existing 24-reset fitting allowance to measure whether the evidence earns its cost. [Matched cost protocol](OFFLINE_MATCHED_PREFIX_EVIDENCE_ALLOCATION.md)

All 240 scored pairs reproduced byte for byte. The scored CSV SHA-256 was `9e38d282f5f9f4766dd1b9e2aea3acc8aa5a958249a89777db4f90d59e0d131b`. Both prescribed protected assessments completed on every retained history.
