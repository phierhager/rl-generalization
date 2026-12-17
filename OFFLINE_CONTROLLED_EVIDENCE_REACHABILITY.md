# Budget time to reach a decisive observation

Some decisive observations require several protected actions to make them available. A report can be informative about which world is present while leaving every world that would make deployment unsafe compatible with the data. Preparation actions can give identical immediate readings in all worlds while making a decisive report reachable later. Fixed-cost independent probe analyses leave out this dependence on the controlled state. [Independent-probe deadline analysis](OFFLINE_DEADLINE_IDENTIFICATION_FRONTIER.md)

## Exact frontier with one candidate and certain adverse harm

Consider a disclosed finite bank with a favorable world \(0\), in which the candidate earns one unit per operating step. Every deployment of the candidate causes harm in each adverse world. Protected preparation and readout actions cause no harm in the bank. Require at most 5% harm among deployments in every world that permits one. Retreat makes no deployment and earns zero incremental gain.

At a public history \(h\) with positive probability in an adverse world, any positive probability of deployment would give that world 100% harm among deployments. Every valid rule must therefore wait until the history excludes all adverse worlds. At the first such history immediate release is safe and maximizes remaining favorable gain. This reduction depends on having a single candidate with certain adverse harm and a known support model. With partial adverse harm or several candidates, the corresponding risk constraints can depend on the mix of releases.

Let \(t\) be the number of interactions left. When \(h\) excludes every adverse world, set \(V(h,t)=t\). Otherwise,

$$
V(h,t)=\max\left\{0,\max_{a\text{ protected}}\sum_o P_0(o\mid h,a)V(hao,t-1)\right\},
\qquad V(h,0)=0.
$$

The exact favorable gain frontier as a fraction of an oracle that can deploy immediately is \(V(h_0,T)/T\). The same bound holds for randomized rules because their conditional expected value is an average over the available choices. The favorable posterior over latent state determines the predictive terms. The possible latent states in the adverse worlds determine release eligibility. Adverse posterior probabilities within those supports do not enter the optimization. These quantities are computed from the supplied model bank. Observing zero failures in a finite collection does not establish an exact support exclusion.

## Delayed and latent access to evidence

Use two adverse alternatives, each ruled out by a different readout. A readout requires preparation and resets that preparation after it is issued. In the favorable world, a ready readout yields its decisive symbol with probability \(3/4\). Each relevant adverse world rules out that symbol. A separate noisy report can favor the correct world but has common support. Compare a fixed alternating schedule, a rule that maximizes one-step information about the world, and the finite-horizon rule above. Use exact rational propagation and keep the same support gate for all three rules. [Executable fixtures and independent recursions](wide_transfer/stateful_evidence_frontier.py)

| Evidence access | Clock | Fixed schedule gain | One-step information gain | Best attainable gain | Best rule release by clock |
| --- | ---: | ---: | ---: | ---: | ---: |
| Immediate | 16 | 81.25% | 83.33% | 83.33% | 100.00% |
| Two preparation steps | 32 | 71.90% | 0% | 75.00% | 100.00% |
| Two preparation steps | 64 | 85.94% | 0% | 87.50% | 100.00% |
| Hidden stochastic preparation | 32 | 16.96% | 0% | 34.75% | 79.28% |
| Hidden stochastic preparation | 64 | 39.81% | 0% | 64.12% | 98.94% |
| Observationally identical adverse alternative | 64 | 0% | 0% | 0% | 0% |

In the stochastic fixture the first preparation action advances the stage, and each subsequent preparation has a 25% chance of making the readout ready. The readiness state stays hidden. The best rule adapts the number of preparation actions to its remaining time and the witnesses still needed. At 64 interactions it releases in 98.94% of favorable histories, yet the exact maximum cumulative gain is 64.12% because time spent obtaining evidence earns no gain. In the two delayed fixtures, the one-step rule keeps choosing the informative report and never gains access to the decisive observations. Adding an adverse world with exactly the favorable observation law forces abstention even if every other alternative has been excluded.

Independent forward propagation matched the Bellman value at all 16 fixture and clock combinations. A second dynamic program keyed only by the number of missing witnesses and the preparation count matched all 16 bounds. All methods had zero adverse deployments under the specified support model. All 48 records reproduced exactly. The comparison gives a finite-budget diagnostic for a specified evidence model and says how much value could remain after collecting sufficient evidence. [Exact gain and release curves](wide_transfer/stateful-evidence-frontier.csv)
