# Center candidate comparisons using existing fitting returns

The matched screen compared stationary and clock-conditioned policies using the existing six protected episodes. Most candidates disagreed on almost every episode, and the screen still lost substantial gain on a delayed latch action edit. This development comparison tests whether a pooled outcome predictor can make a fixed screen more informative. [Matched selection development](WIDE_TRANSFER_MATCHED_CLOCK_CANDIDATE_DEVELOPMENT.md) · [Identification and variance calculation](OFFLINE_DISAGREEMENT_CENTERING.md)

Both arms fit and compare the same two policies. For each initial public reading, pool the 20 ordinary fitting returns that were already collected, with a four-observation shrinkage weight toward their global mean. Freeze the predictor before the screen. On a differing history, subtract the predicted excess return from the assigned outcome and add that same prediction to both policy estimates. The matched comparison without centering uses the existing score. Both arms use three complete episodes per policy and the same minimum nomination margin. Each nominee still faces the independent entry and operating tests. [Implementation](wide_transfer/centered_clock_candidate_development.py)

Use disclosed magnetocaloric control, antithetic sampling, fluidic division and delayed latch exchange on draws 2275500–2275515 across all seven laws. Reserve 2275499 for engineering. On the centered arm's own screen episodes, compare the raw and centered score second moments. The intended reduction is at least 20% across at least three families in the ordinary laws. Compare final and cumulative gain with the uncentered screen. Require preservation within five points per family averaged over ordinary laws and a final gain improvement of five points in at least two ordinary cells. Record agreement, clock nominations, operating losses, paid losses and scope failures. A lower per-episode second moment supplies one indicator of screening precision. Operational gains measure whether the procedure makes better choices at the complete-episode budget.

## Development results

Centering reduced the ordinary per-episode score second moment by 67.91%–79.82% across the four families. The largest final gain improvement in any ordinary cell was 3.80 points, after observation recoding in delayed latch exchange. The comparison passed its second-moment and preservation criteria and missed the gain criterion. Across 576 screens per arm, the uncentered rule nominated 157 clock policies and the centered rule nominated 155. Both arms recorded zero operating losses, paid losses and scope failures.

| Disclosed family | Score second moment reduction | Mean ordinary final gain, uncentered → centered | Mean ordinary cumulative gain, uncentered → centered |
| --- | ---: | ---: | ---: |
| Fluidic jet | 67.96% | 64.80% → 64.70% | 42.12% → 42.08% |
| Magnetocaloric regenerator | 79.82% | 52.93% → 53.49% | 44.49% → 44.98% |
| Antithetic sampling | 75.34% | 21.24% → 21.26% | 17.91% → 17.92% |
| Delayed latch | 67.91% | 71.64% → 72.40% | 50.40% → 50.73% |

The six-episode screen assigns exactly three resets to each policy. A constant prediction cancels from the complete contrast when every reset contains a disagreement. It can still remove most of the per-episode score's second moment. Disagreements occurred on 3,404 of 3,456 resets in each arm. To forecast selection benefit under this design, measure the variation the predictor removes from the whole balanced contrast. For independent reset groups of size $m$, its variance is $[\mathrm{Var}(D_0)+\mathrm{Var}(D_1)]/m$, where $D_j$ is the outcome residual on differing histories in arm $j$ and zero elsewhere. A center that tracks the pooled conditional mean across histories can reduce that variance. The complete matched development comparison measures the remaining effect on deployment. [Complete disclosed comparison](wide_transfer/centered-clock-candidate-development.csv)

Independent execution reproduced all 896 records byte for byte, with SHA-256 `64c1550bda6c23d12a93da50676808d278d6ec5c8544e035c219ac4399ca4156`.
