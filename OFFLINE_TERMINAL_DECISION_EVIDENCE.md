# Price a protected test when its decision only matters at completion

A change to one command can matter even when almost every rollout gives identical terminal feedback. Consider a terminal payoff that requires all $H$ commitments to be correct. The tested command determines one commitment. Each of the other $H-1$ commitments succeeds with independent probability $p$. The two possible effects of the tested command then differ only on the fraction $q=p^{H-1}$ of rollouts where all other commitments succeed.

Allow a background probability $\beta$ of falsely observing completion. If the tested command is wrong, completion is observed with probability $\beta$. If the command is right, it is observed with probability $\beta+(1-\beta)q$. Count complete protected trials and use an exact one-sided binomial test. Split the 5% false-certificate budget across the prespecified candidate count and require 95% power. The experiment keeps the background model and protected test law fixed. [Exact test budgets](wide_transfer/terminal-decision-probe-budget.csv) · [Reproduction](wide_transfer/terminal_decision_probe_budget.py)

| Decisions | Success of each other commitment | Pivotal rollout probability | Trials for one candidate | Trials for 32 candidates |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 90% | 72.90% | 3 | 6 |
| 16 | 90% | 20.59% | 23 | 39 |
| 32 | 90% | 3.82% | 269 | 501 |
| 32 | 97% | 38.90% | 10 | 16 |
| 64 | 90% | 0.13% | 132,708 | 258,728 |
| 64 | 97% | 14.68% | 36 | 62 |

The table uses a 2% background false-completion rate. With no false completions, the first success resolves the tested effect and the trial budget grows in proportion to $1/q$. At a fixed positive background rate, the Bernoulli Kullback–Leibler divergence between the two hypotheses is quadratic in $q$ as $q$ approaches zero. A test with fixed false-positive and detection probabilities therefore needs at least order $1/q^2$ trials in that limit. Better control over the other decisions can make the tested command substantially easier to identify.

The probability that a rollout reaches the relevant decision consequence is a quantity to measure before allocating protected experience. It depends on the policy used for the rest of the trajectory and the terminal objective. The calculation assumes known background error and independent resets. Its false-certificate limit concerns the test of the candidate effect. A separate release audit measures harm under the executed policy. [Ambiguous payoff bindings](OFFLINE_REPLY_BINDING_FRONTIER.md)
