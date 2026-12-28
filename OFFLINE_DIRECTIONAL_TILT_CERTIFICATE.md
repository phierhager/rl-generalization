# Certify a supported policy change from a directional return score

Fix an offline logging policy $b$ and a bounded proposed action score $g_t(h,a)$. At each public history, form $\pi_\eta(a\mid h)\propto b(a\mid h)\exp[\eta g_t(h,a)]$ with a common step $\eta\ge0$. The tilt keeps the logging policy's support. It can change the relative likelihood of complete paths, including paths absent from the finite data, and applies when the logging propensities are known.

Write $S_\eta$ for the sum of the action scores centered by their conditional means under $\pi_\eta$, and $V_\eta$ for the sum of their conditional variances. Differentiating a fixed finite-horizon path likelihood gives

\[
J'(\eta)=\mathbb E_{\pi_\eta}[Y S_\eta],\qquad
J''(\eta)=\mathbb E_{\pi_\eta}[Y(S_\eta^2-V_\eta)].
\]

The centered action increments are martingale differences under the tilted policy. As a result $\mathbb E[S_\eta^2]=\mathbb E[V_\eta]$. For any terminal outcome $Y$ in $[0,1]$, this proves $|J''(\eta)|\le \mathbb E_{\pi_\eta}[V_\eta]$. If $r_t$ uniformly bounds the action-score span at step $t$, then $M=\tfrac14\sum_t r_t^2$ bounds this curvature. Steps on which the proposed score is constant cost zero curvature, even when they extend the episode and affect future observations.

Let $L$ lower-bound $\mathbb E_b[Y S_0]$, let $q$ upper-bound baseline harm, and let $U$ upper-bound $\mathbb E_b[\mathbf 1_{\rm harm} S_0]$. The supported step has simultaneous bounds

\[
J(\pi_\eta)-J(b)\ge \eta L-\tfrac12 M\eta^2,
\quad
\Pr_{\pi_\eta}(\mathrm{harm})\le
q+\min\{\eta U+\tfrac12 M\eta^2,\tfrac12\eta\sqrt M\}.
\]

The second harm bound follows from the path KL chain rule, the conditional log-normalizer curvature and Pinsker's inequality. Both hold uniformly over the step size. When $L>0$, maximizing the certified gain inside a harm radius uses at most $L/M$. This estimate concerns expected gain and the specified path harm event, with no global world model. Baseline actions with zero probability require additional evidence or structural assumptions before the method can cover them.

For the finite-data fixture, freeze the direction before taking independent logging trajectories. The score-product second moment is at most $M$. Its centered range is bounded by $R+\sqrt M$ for $R=\sum_t r_t$. Use a one-sided Bernstein margin and a binomial baseline-harm bound, allocating the 5% error budget across both score directions and the baseline risk. [Exact implementation and enumeration check](wide_transfer/offline_directional_tilt_certificate.py)

| Fixture at 128 steps | Logging trajectories | Chosen step | Certified gain | True gain | Certified harm upper bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Graded, two scored decisions | Population moments | 0.298 | 4.60 points | 6.68 points | 5.00% |
| Graded, two scored decisions | 8,192 | 0.233 | 3.42 points | 5.25 points | 5.00% |
| Graded, eight scored decisions | 8,192 | 0.100 | 1.01 points | 2.32 points | 4.35% |
| Sparse, eight scored decisions | 8,192 | Abstain | 0 points | 0 points | 2.71% baseline bound |

The fixture changes selected binary commands and has an independent adverse event possible when both first commands are active. In the first row the directional harm test permits a step of 0.298, versus 0.080 from total variation alone. The exact calculations coincide at horizons 32 and 128 because the inserted decisions have constant direction scores. Sparse eight-decision returns leave the derivative unresolved even at the largest logged sample. All 36 rows reproduced byte for byte with SHA-256 `9b1d3c5515c31fb9dd8c33119717416efb9cd87d781d6f345dcf358a2e097770`. [Complete fixture records](wide_transfer/offline-directional-tilt-certificate.csv)
