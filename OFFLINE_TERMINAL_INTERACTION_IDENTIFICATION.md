# Test whether the logging rule can falsify a terminal interaction

The additive control showed that full-episode randomization can identify one policy contrast while leaving another unobserved. Here the main action effects have support under all three logging rules. The return can also depend on an interaction between actions in the two contexts, which reverses the ranking of a fixed candidate and reference. [Additive comparison](OFFLINE_DECISION_DIRECTION_ASSIGNMENT.md)

An episode visits each context in half its decisions. Let \(X_1,X_2\) be signed assignment counts divided by the horizon. Independently sample a bounded terminal payoff with Bernoulli mean \(0.5+0.05X_2+\gamma X_1X_2\), where \(\gamma\) is 0.60 or −0.60. The candidate sets \((X_1,X_2)=(0.5,0.5)\), while the reference sets \((0.5,-0.5)\). Their true gains are +0.35 and −0.25 in the two worlds. Compare per-decision randomization, one independent randomized assignment per context in an episode, and randomizing one context while balancing choices in the other. Fit data from the third rule identify both main directions, with an exactly zero interaction feature throughout the log.

Compute the exact single-episode KL divergence between the two logged-data laws. Under independent decisions, the interaction second moment is \(1/(4T^2)\). Joint context assignments give \(1/16\), and balanced assignments outside one randomized context give zero. For \(n\) independent observations, Pinsker's inequality bounds the power of any test with false release probability at most 5% by \(0.05+\sqrt{n\,\mathrm{KL}/2}\). The bound measures distinguishability of these two worlds. A model might require additional evidence for another structural alternative.

As a constructive comparison, use the exact likelihood ratio between the declared worlds with threshold 20 under the harmful world. The probability of false release at a fixed sample size is at most 5%. In the harmful world a mistaken release is harmful by design, so conditional harm among such releases is one. This two-world error test addresses how much evidence can reveal the omitted structure. Evaluate 4,096 replicates per cell at horizons 16, 64, 128 and 256 and at 24, 72, 256 and 1,024 resets. The predeclared comparison requires at least 80% true release after 72 joint-context resets at every horizon, no releases under the uninformative one-context logs, and less than 10% true release after 1,024 per-decision resets at horizons 64 and longer. [Exact information and simulation](wide_transfer/terminal_interaction_identification.py)

## Results

All three comparisons passed. After 72 joint-context resets, true release ranged from 97.80% to 98.10% across horizons. After 1,024 independent per-decision resets, true release was 46.70% at horizon 16 and zero on the 4,096 replicates at each longer horizon. The isolated-context logs produced zero releases at all sample sizes. Observed false release was at most 0.71% across the 48 cells. Independent execution matched every cell byte for byte with CSV SHA-256 `e69f71b7d98d388b0f549ec507de2a8ee67026eb82e4510a68bf93cdced52ced`. [Matched results](wide_transfer/terminal-interaction-identification.csv)

| Horizon | Per-decision KL per episode | Necessary per-decision resets for 80% true release at 5% false release | Joint-context KL per episode |
| ---: | ---: | ---: | ---: |
| 16 | 0.002825 | 399 | 0.186257 |
| 64 | 0.000176 | 6,397 | 0.186257 |
| 128 | 0.000044 | 25,596 | 0.186257 |
| 256 | 0.000011 | 102,393 | 0.186257 |

The missing cross-context measurement explains the gap despite variation in both main effects. For a policy pair whose value depends on a joint decision, randomization that exposes the joint choice can yield far more evidence than additional independent actions. General candidate admission still needs a sampling rule for the effects and structural alternatives that the evaluator has yet to identify.
