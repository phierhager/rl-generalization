# Action timing can identify a counterfactual direction

Two continuous systems differ only in whether control takes effect immediately or one step later. For these two systems the offline logger can spend equal time with either command and still leave the decision-relevant delay unidentified. The relative timing of nearby commands determines how much evidence a trajectory contributes. This reduced comparison complements the disclosed protected probes that isolate the origin of delayed service replies. [Anonymous reply frontier](OFFLINE_ALIASED_REPLY_FRONTIER.md)

## Exact comparison

Write the three publicly known coefficients as retention \(a\), drive strength \(\beta\) and process noise \(\sigma\). The hidden delay is \(\theta\in\{0,1\}\).

\[
X_{t+1}=aX_t+\beta u_{t-\theta}+\epsilon_t,
\qquad \epsilon_t\stackrel{\mathrm{iid}}{\sim}\mathcal N(0,\sigma^2).
\]

For each complete trajectory, subtract \(aX_t\) from \(X_{t+1}\). The two resulting Gaussian vectors have covariance \(\sigma^2 I\) and their means differ by \(\beta(u_t-u_{t-1})\) at time \(t\). Their standardized distance is

\[
D_{\mathrm{path}}=\frac{\beta}{\sigma}\sqrt{\sum_t (u_t-u_{t-1})^2}.
\]

If the record keeps only the final state and all commands, the corresponding distance is

\[
D_{\mathrm{last}}=
\frac{\beta\left|\sum_t a^{H-1-t}(u_t-u_{t-1})\right|}
{\sigma\sqrt{\sum_t a^{2(H-1-t)}}}.
\]

The constant logger chooses an initial sign uniformly over episodes and holds it. An alternating logger also has equal marginal frequencies over episodes when its initial sign is randomized. The constant logger gives identical delay evidence in the two worlds. With an alternating logger, the full state history supplies an independent standardized mean difference at each step. Retaining only the last state loses most of that evidence as consecutive effects cancel. After one isolated switch, adding more steps with unchanged commands adds no delay evidence in the full trajectory.

## What the evidence permits

Suppose release yields 95% of oracle improvement in the favorable system and is harmful in the adverse one. The most powerful release rule among tests with 5% adverse release probability has favorable release probability \(\Phi[D-\Phi^{-1}(.95)]\). This is an upper limit when the two laws and their parameters are known. Exact zero distance allows only chance release with the same probability in both systems. In the adverse world every release in this construction is harmful, so this limit does not satisfy a 5% harm requirement conditional on exposure.

At retention 0.97, drive strength 0.20 and noise standard deviation 0.35, these are the exact normalized gain ceilings.

| Logging rule | 8 steps, full path | 32 steps, full path | 128 steps, full path | 32 steps, last state |
| --- | ---: | ---: | ---: | ---: |
| Keep the initial command | 4.75% | 4.75% | 4.75% | 4.75% |
| Switch once in the middle | 29.24% | 29.24% | 29.24% | 6.92% |
| Switch once at the end | 29.24% | 29.24% | 29.24% | 8.49% |
| Alternate each step | 89.66% | 95.00% | 95.00% | 5.75% |

A separate calculation using the dense state covariance reproduced all 72 distances. Across 16 checks of 500,000 samples per law, the largest absolute simulation error in a release probability was 0.085 percentage points. The comparison assumes the same initial state and the same publicly known retention, drive and noise in the two regimes. It measures identifiability of a delay under those assumptions. Learning additional nuisance parameters or excluding other delay and noise mechanisms requires separate evidence. [Exact cells](wide_transfer/offline-delay-excitation-dec14.csv) · [Reproduction](wide_transfer/offline_delay_excitation.py)
