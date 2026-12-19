# Delayed terminal feedback can make covered actions hard to learn

Take \(K\) binary decisions with unknown preferred commands \(\theta\in\{-1,1\}^K\). A protected episode executes a command vector \(a\) and returns one terminal Bernoulli payoff with mean

\[
p_\theta(a)=\frac12+\frac{\delta}{K}\sum_{i=1}^K a_i\theta_i,\qquad 0<\delta\le\frac14.
\]

The reference has expected payoff \(1/2\) and the oracle earns \(1/2+\delta\). All commands are available to the learner and all protected episodes have zero harm. Intermediate observations reveal the decision index. Queries can adapt to all previous terminal payoffs. For any final command vector, its fraction of oracle gain is \(1-2d_H(a,\theta)/K\).

## A necessary number of terminal evaluations

Let \(\kappa_K\) be the largest Bernoulli KL divergence in either direction between adjacent attainable means. Flipping one preferred command changes the terminal mean by \(2\delta/K\) for every query vector. By the KL chain rule through the adaptive query sequence, the evidence distributions in those neighboring worlds have divergence at most \(n\kappa_K\) after \(n\) episodes. The conditional query rule is the same in both worlds at any shared evidence history.

Pair worlds along each of the \(K\) coordinates. For each pair, the sum of the two error probabilities for that coordinate is at least one minus the total variation between the evidence distributions. Pinsker’s bound then applies to each pair, including when the final policy randomizes. Averaging over the uniform hidden world gives

\[
\inf_{\theta}\mathbb E_\theta[\text{oracle gain fraction}]
\le \min\left\{1,\sqrt{n\kappa_K/2}\right\}.
\]

An 80% worst-world expected gain fraction therefore needs at least \(\lceil 2(0.8)^2/\kappa_K\rceil\) episodes. For fixed \(\delta\), the adjacent Bernoulli divergence scales as \(K^{-2}\). The bound depends on the number of payoff-relevant decisions.

## Compare the amount of decision credit in each outcome

Uniformly random command vectors give a direct comparison. For each coordinate the sign of \(a_i(2Y-1)\) agrees with \(\theta_i\) with probability \(1/2+\delta/K\). Majority vote over independent episodes yields an exact binomial error probability. With independent decision-level Bernoulli outcomes of mean \(1/2+\delta a_i\theta_i\), the same rule uses signs that agree with probability \(1/2+\delta\). This alternate feedback supplies the credit for each decision within the same episode.

| Independent decision directions | Best possible expected gain upper at 96 terminal episodes | Necessary terminal episodes for 80% | Sufficient terminal episodes with random queries | Sufficient episodes with decision feedback |
| --- | ---: | ---: | ---: | ---: |
| 4 | 100% | 34 | 105 | 7 |
| 8 | 68.98% | 130 | 421 | 7 |
| 16 | 34.89% | 505 | 1,681 | 7 |
| 32 | 17.56% | 1,993 | 6,727 | 7 |

The calculation uses \(\delta=0.25\) and reproduces all thirty rows byte for byte. The terminal lower bound applies even when the learner knows the additive payoff form and can choose arbitrary adaptive actions. The decision-feedback count describes the stated richer interface. The experiment gives a finite-experience barrier due to terminal credit resolution with complete action availability. This is a separate constraint from the observed guard bottleneck, where broadening the same training vocabulary made near-oracle performance feasible for guarded public witnesses while terminal fits improved less. [Exact calculation](wide_transfer/terminal-feedback-information.csv) · [Implementation](wide_transfer/terminal_feedback_information.py) · [Verified protected comparison](WIDE_TRANSFER_LOCAL_SCOPE_REPLICATED_READING_SUPPORT_RESULTS.md)
