# Validate the interaction error in a specific policy comparison

A two-event model can predict similar average returns while misranking the two command combinations under consideration. Let $Q_{ij}$ be the expected complete return from fixing command $i$ at the first verified event and command $j$ at the second, with a common reference outside the two events. This defines policies over complete histories and allows the first command to change the histories at the second. For a population with the same pre-intervention distribution, write the additive projection and interaction as

$$
A_{ij}=\overline Q_{i\cdot}+\overline Q_{\cdot j}-\overline Q_{\cdot\cdot},\qquad B_{ij}=Q_{ij}-A_{ij}.
$$

For fixed proposed and reference commands $c=(i,j)$ and $b=(r,s)$, the error in the additive estimate of the gain is $B_c-B_b$. It is a linear contrast with coefficients

$$
w_{uv} = \mathbf 1\{(u,v)=c\}-\mathbf 1\{(u,v)=b\}
 -\frac{\mathbf 1\{u=i\}-\mathbf 1\{u=r\}}{n}
 -\frac{\mathbf 1\{v=j\}-\mathbf 1\{v=s\}}{m},
$$

for $m$ first-event and $n$ second-event choices. The grand mean cancels. If the policies share one first-event command, only their two second-event columns can contribute to this error. If both commands change, only the two rows and columns can contribute. This gives an exact decision-relevant validation contrast for arbitrary joint effects in the other cells.

If available evidence supplies simultaneous cell intervals $[L_{uv},U_{uv}]$, the interval width for this contrast is exactly $\sum_{uv}|w_{uv}|(U_{uv}-L_{uv})$ over the rectangular set. Use the lower endpoint where $w_{uv}\ge0$ and the upper endpoint where $w_{uv}<0$ to get the worst-case signed error. Unsupported cells in this decision direction can therefore erase a nominal advantage. Unsupported cells with zero weight have no effect on the contrast. This uses local uncertainty multiplied by decision sensitivity without a global return model.

In the numerical example the additive model assigns the candidate a six-point gain. Two interaction matrices each have Frobenius norm 0.12. An interaction on different rows and columns leaves the true gain at six points. An interaction on the candidate's and reference's rectangle reverses the gain to a six-point loss. Calibration of total interaction strength alone cannot distinguish these cases. [Exact example and design](wide_transfer/decision_relevant_factorial_error.py)

## Cost of a directional check

For independent protected returns in $[0,1]$, let $N_{uv}$ be the reset count and $c_{uv}$ the cost in a cell. With the policy comparison fixed before validation, weighted Hoeffding gives a two-sided error radius

$$
\epsilon=\sqrt{\frac{\log(2/\alpha)}{2}\sum_{uv:w_{uv}\ne0}\frac{w_{uv}^2}{N_{uv}}}.
$$

The continuous minimum-cost allocation has counts proportional to $|w_{uv}|/\sqrt{c_{uv}}$. Rounding each positive count up preserves the requested error radius. Use $c_{uv}=120+3u+5v$, $\alpha=0.025$, and a five-point radius in square tables with four, eight or sixteen options per event. Compare equal trials in the full table, equal trials only in the needed cells, and the weighted allocation. The estimate checks structural error in the additive projection for the fixed decision. Direct complete-policy comparison is a separate way to estimate gain when both policies can be tested. Independent evidence about raw harm remains necessary. [Computed budgets](wide_transfer/decision-relevant-factorial-error.csv)

| Choices per event, both commands change | Decision-relevant cells | Full-table charge | Uniform charge on those cells | Weighted charge |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 10 | 1,852,224 | 1,143,608 | 1,020,493 |
| 8 | 26 | 12,455,680 | 4,744,520 | 2,388,581 |
| 16 | 58 | 70,686,720 | 13,781,456 | 3,497,140 |

## When measuring variance pays for itself

Take independent pilot pairs from each needed cell. The mean of the squared within-pair return differences estimates twice that cell's variance. The differences squared lie in $[0,1]$. Invert a binary KL concentration bound on their means with half the error allowance divided across the needed cells and cap the resulting variance bounds at $1/4$. Allocate fresh confirmation samples using those variance bounds in the weighted Bernstein radius. Charge both pilot returns per pair. Conditional on the pilot, the confirmation counts are fixed and its returns are independent of the pilot. A union bound preserves the total error allowance.

The numerical comparison uses the eight-choice contrast where both commands change, first with low variance in every cell and then with some higher-variance cells. Draw 128 independent pilot cohorts for each of four pilot lengths. Keep the original radius and error allowance and report the total charged pilot and confirmation budgets. An accurate variance estimate can reduce confirmation charge only when its sampling cost is recovered. [Variance calibration table](wide_transfer/decision-relevant-factorial-calibration.csv)

At 64 pilot pairs per needed cell, the median total charge fell from 2,388,581 under the directional Hoeffding design to 1,305,908 in the low-noise fixture and 1,703,996 with mixed noise. These are 45% and 29% reductions after charging the pilot. With four pilot pairs per cell, the variance-sensitive design cost more in both fixtures. The geometric contrast and its calibrated allocation reproduced byte for byte, with CSV SHA-256 digests `e0052c7bde72e3ecc41fe50c591dfeb26f177f349cf61b3ac558f514e86648cb` and `df192855f867aff132e01631fac9d59355d6a32a7e5f4dbd117aadc4114196cb`. These are charged-cost bounds for the specified payouts and accuracy. The required interactions still exceed the limited fitting budgets in the live studies. [Exact example](wide_transfer/decision-relevant-factorial-error.csv) · [Calibration fixtures](wide_transfer/decision-relevant-factorial-calibration.csv)
