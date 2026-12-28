# Use the known action assignment to estimate terminal-credit covariance

Let $\phi_t$ be the public features before a randomized action and $p_t$ its known conditional probabilities. Define the centered decision contrast $Z_t = \phi_t\otimes(e_{A_t}-p_t)$. For $s<t$, $Z_s$ is determined before $A_t$ is assigned, and $\mathbb{E}[Z_t\mid H_t]=0$. Consequently $\mathbb{E}[Z_s Z_t^\top]=0$. The covariance of the trajectory sum therefore equals the sum of the expected conditional action covariances.

The conditional estimator replaces the empirical covariance of the summed trajectory contrasts with the sum of $\phi_t\phi_t^\top\otimes[\operatorname{diag}(p_t)-p_t p_t^\top]$ over recorded decisions, with the same horizon normalization. It keeps the observed episode return to estimate the terminal-credit direction. Under uniform assignment the action covariance acts as $1/|\mathcal{A}|$ on centered command weights, so one smaller context matrix suffices. This uses the known source randomization. The return gradient still depends on a single outcome per trajectory and on which contexts the source reaches. [Estimator and exact two-decision fixture](wide_transfer/predictable_terminal_credit_development.py)

Both estimators use the same independently randomized histories, factored public hypotheses and terminal rewards. For each of eight disclosed draws per condition, fit on nested prefixes of 24, 48 and 72 protected resets. Assess each frozen policy on 24 independent protected resets. The table gives mean oracle-envelope gain at the endpoints of the budget sweep. [Complete matched records](wide_transfer/predictable-terminal-credit-development.csv)

| Disclosed law | 24 resets, empirical → conditional | 72 resets, empirical → conditional |
| --- | ---: | ---: |
| Conveyor dynamics | 47.21% → 55.65% | 67.18% → 75.51% |
| Optical-trap dynamics | 55.28% → 50.96% | 79.03% → 72.82% |
| Fermenter dynamics | 75.94% → 67.58% | 86.02% → 79.27% |
| Buoyancy objective | 23.82% → 45.22% | 40.07% → 48.18% |

Conditional covariance won 144, lost 140 and tied four of 288 matched comparisons. It improved all three mean buoyancy laws at every budget and reduced mean fermenter dynamics gain at every budget. The exact covariance identity leaves the finite-sample policy ranking open. A separate protected return comparison tests which fitted policy works under the current law. All 576 records reproduced byte for byte with SHA-256 `31981aed2e860446185e95df5f288446cf1a4ea5d1e0ab8d90e14447857e91d3`. No assessment recorded a raw loss in this protected experiment.
