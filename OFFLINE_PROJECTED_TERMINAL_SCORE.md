# Center the score that drives the decision

For a protected logger with known probabilities \(p_t(a\mid H_t)\), let \(Z_t=\phi(H_t)\otimes(e_{A_t}-p_t)/H\). The centered action score has conditional mean zero. The episode statistic \(G=(Y-c)\sum_t Z_t\) estimates the gradient of terminal return for the corresponding local logit perturbation. Any state-only correction \(b_t(H_t)Z_t\) fitted on separate episodes has expectation zero. For an action-conditioned forecast \(q(H_t,a)\), the correction

\[
 Z_t q(H_t,A_t)-\sum_a p_t(a\mid H_t)
 \frac{\phi(H_t)\otimes(e_a-p_t)}{H}\,q(H_t,a)
\]

also has conditional mean zero. These identities hold for any fixed forecast under the declared action randomization. The greedy policy composed from the estimated direction still needs independent return and safety evidence. [Conditional covariance](OFFLINE_PREDICTABLE_TERMINAL_CREDIT.md) · [Action-conditioned comparison](wide_transfer/conditioned_terminal_score_development.py)

For the state-only correction, martingale orthogonality removes all covariances between different corrected score terms. Minimizing \(\operatorname{tr}\operatorname{Cov}(G-\sum_t b_tZ_t)\) in the population then gives

\[
 b_t^*(H_t)=
 \frac{\mathbb E[\langle G,Z_t\rangle\mid H_t]}
      {\mathbb E[\lVert Z_t\rVert^2\mid H_t]}.
\]

The numerator uses the whole trajectory score, including earlier and later decisions. Optimally predicting the payoff given the present history is a different regression target. In an exact two-decision fixture sharing score coordinates across time, the uncorrected, return-centered and projected estimators have the same mean \((0.302,0.235)\). Their total variances are 0.20331, 0.09811 and 0.08535. [Projection and exact fixture](wide_transfer/projected_terminal_score_development.py)

## Estimate the corrections from limited terminal data

In six disclosed freeze–thaw and delta-sigma change conditions, use 24 or 48 protected randomized fitting trajectories, two cross-fit folds and the same conditional covariance. Evaluate the resulting greedy policies on 24 separate matched assessment resets. The first study compares constant, state-based, and action-augmented forecasts of terminal payoff. The second learns the projection directly by regressing the score inner product on predecision features, weighted by the predictable squared score length. It also retains the constant and state-based controls. Both studies use distinct fresh draws, and all 1,152 arm records reproduced byte for byte. [Action-conditioned records](wide_transfer/conditioned-terminal-score-development.csv) · [Projected-score records](wide_transfer/projected-terminal-score-development.csv)

In the action-conditioned study, the mean episode score variance rose in all twelve law-budget cells when the action forecast was used. The increase ranged from 0.2% to 24.8%. The largest gain improvement from either learned center was 3.26 oracle points. In the second study, the fitted score projection also raised variance in all twelve cells, by 1.0%–24.5% relative to the constant center. Its mean gain differences ranged from −2.96 to +1.88 oracle points. The population projection demonstrates how variance can be removed. Its empirical fit consumes information from the same limited number of terminal outcomes, and in these two studies that estimation noise outweighed the projected reduction.
