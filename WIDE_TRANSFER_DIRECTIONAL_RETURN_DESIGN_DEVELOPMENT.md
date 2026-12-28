# Use protected returns to resolve uncertain action comparisons

The transition learner estimates a delay from separate fitting and checking sets of short, randomized command sequences. Given the checked modal graph, every observed state and command has a feature vector for terminal-return regression. The complete-trial feature is the average of those vectors over the trial. The return depends on the regression model and the inferred current state.

Let $D$ contain action feature contrasts centered within each state, and let $C$ be the regularized inverse Gram matrix of the complete episodes collected so far. If a future episode had feature vector $x$, its addition would reduce the sum of contrast variances by

\[
\frac{\lVert D C x\rVert^2}{1+x^\top C x}.
\]

The directed arm forecasts that reduction under a fixed library of command policies and chooses the largest mean across observed starting states. Every fourth trial uses uniformly randomized commands. Each authenticated complete episode updates the design matrix with its observed feature vector. All arms use the same terminal-return features, and separate returns screen and assess the resulting policies. The prospective variance is conditional on the transition and reward models. The full independent pressure and gain audits are required for any live deployment. [Fitting and evaluation](wide_transfer/delayed_reward_contrast_development.py)

| Disclosed lagged-feedback setting | 20 randomized fit episodes | 20 directed fit episodes | 32 randomized fit episodes |
| --- | ---: | ---: | ---: |
| Ordinary mean gain | 80.83% | 92.57% | 89.42% |
| Quiet mean gain | 76.91% | 85.76% | 87.01% |
| Ordinary remaining contrast variance | 44.49% | 26.76% | 31.34% |
| Quiet remaining contrast variance | 48.55% | 32.24% | 34.24% |

The two short arms use 3,592 protected interactions. The long randomized arm uses 5,116. Those counts include short identification and separate return screening. Directed fitting reached 90.17%–95.00% gain across the five ordinary laws and 82.69%–93.08% in the quiet variant. Both older comparison families, concurrent fault isolation and refractory telegraph control, declined after 544 interactions because their predictive checks did not identify a positive action delay. There were zero scope failures across all 720 records. Independent execution and a subsequent extraction of the shared fitting function both reproduced the file exactly. The draws were 2262900–2262911 and the SHA-256 digest was `d27bceaf0d83c3757d5a9fc7149455290a458b48232e1120748cc18515627b3d`. [Fixed-law records](wide_transfer/directional-return-design-development.csv)

## Live admission and repair

All live arms reuse the same archive transport, readout monitoring and independent deployment audits. The longer live reference uses its existing passive or protected excitation gate and 32 complete fitting episodes plus eight predictive checks. The shorter designs identify delay from the same short pulses, then use 20 full returns. [Live comparison](wide_transfer/delayed_reward_contrast_live_development.py)

| Setting and checkpoint | Full randomized fit | Short uniform fit | Short directed fit |
| --- | ---: | ---: | ---: |
| Ordinary lagged feedback, early mean | 46.73% | 33.06% | 33.62% |
| Ordinary lagged feedback, final mean | 93.40% | 67.45% | 88.13% |
| Quiet lagged feedback, early mean | 36.41% | 37.49% | 38.87% |
| Quiet lagged feedback, final mean | 64.13% | 63.09% | 62.92% |

The short directed arm preserved 88.98% stationary gain in the ordinary process and 83.46% in the quiet process. After quiet observation recoding it increased final gain from 75.20% with the long reference to 83.37% and reduced median recertification among repaired draws from 15,890 to 13,605.5 interactions. Quiet objective recovery fell from 55.83% to 38.60%. The ordinary objective and action edits had zero early gain with directed fitting. Every arm recorded zero raw, paid or scope losses and zero adverse final active controllers. All 1,008 records independently reproduced on draws 2263000–2263011. The SHA-256 digest was `c25cdb20c20ffa555f3968a0c89e4a7ae0ab68906a8bc3055f83bafdc62faa4a`. [Live records](wide_transfer/directional-return-live-development.csv)

On fresh disclosed draws, an additional arm extended weak short fits from 20 to 32 returns when the protected proposal screen showed less than 80% of the payoff range and sufficient time remained for the independent audit. Compared with short directed fitting, final gain rose from 85.55% to 87.93% on ordinary lagged feedback and from 63.74% to 66.00% in the quiet variant. Early gain fell by 1.31 and 2.05 points, respectively. The corresponding long randomized fit reached 93.34% and 84.50% at the final checkpoint. One aliased concurrent-fault draw caused the same raw loss in all three arms. All arms preserved the paid floor and verified scope and had zero adverse final active controllers. Independent execution matched all 1,008 records on draws 2263100–2263111. The SHA-256 digest was `39711e993abb2061f91fe80da2ac2aef44766071a056d6744a84f073f6037913`. [Extended-fit records](wide_transfer/directional-return-staged-development.csv)
