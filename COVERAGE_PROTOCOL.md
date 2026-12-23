# What does passing held-out tasks certify?

## Claim

A held-out pass certifies an agent only up to the number of independent rules that the tasks demanded. An agent's coverage, measured on calibration families, predicts where it fails on unseen families with higher demand. That forecast is more accurate than the agent's held-out score.

## Motivation

One frozen learner cleared all 15 conditions of a held-out panel and none of the 15 conditions of the next. The first panel used one probe cue for every measurement, so a single learned rule was reused. The second gave each context its own cue. The learner keeps at most two producers because `MAX_ROLES = 2` in its source. A replay of the original discovery code on two of the failed tasks finds all three contexts in every seed and discards one. Raising the constant to four keeps all three. [Recorded selections](coverage_study/tests/original_selection.json)

That case motivates the question and cannot answer it. The limit was set by hand and the explanation came after the result. This study tests agents with no such setting and records its forecasts first.

## Definitions

An episode has $m=12$ decisions. Each follows one of $c$ independent rules, used $m/c$ times. A rule is a measuring action and a polarity, drawn uniformly and independently per task instance. $c$ is the **demand**. A decision has a fair latent bit, and the correct command is that bit after the rule's polarity.

Gain is 0 for making no commitment, 1/2 for guessing and 1 for a controller with every rule and every reading. The credits for a correct and a wrong commitment are $x=w/(2w-1)$ and $1-x$, where $w$ is the accuracy of the full-information controller. This normalisation holds in every family, whatever its noise.

A rule is **covered** in an episode if two things hold. The agent obtains a reading for at least one of the rule's decisions, and in some earlier training episode it obtained a reading for that rule before committing. The second condition is the only way to learn the polarity, since a reward for a guess carries no information about it. Coverage counts whether evidence was obtained, not whether it turned out to be useful. Let $K$ be the number of covered rules, and take expectations over instances, episodes and the agent's randomness.

## Theorems

**1. Ceiling.** $\mathbb E[G]\le\frac12\left(1+\mathbb E[K]/c\right)$.

*Proof.* Take one decision. Suppose first that it has no reading, or that the polarity of its rule was never exposed. The correct command is then a fair bit given everything the agent has seen. A commitment earns $\frac12x+\frac12(1-x)=\frac12$ in expectation, and no commitment earns 0. Now suppose that it has a reading and an exposed polarity. Whether the agent obtains the first reading is settled by events that are independent of this decision's bit and readings. Conditioning on it therefore leaves the evidence law unchanged, no controller is right more often than $w$, and the expected credit is at most 1. Decisions of the second kind belong to covered rules, and each rule governs a fraction $1/c$ of the decisions. Summing gives $\mathbb E[G]\le\mathbb E[K]/c+\frac12(1-\mathbb E[K]/c)$. $\square$

**2. Certificate.** $\mathbb E[K]\ge(2\,\mathbb E[G]-1)\,c$. With $n$ independent episodes and mean gain $\bar G$, with probability at least $1-\delta$,
$$\mathbb E[K]\ge\left(2\bar G-1-2(2x-1)\sqrt{\frac{\ln(1/\delta)}{2n}}\right)c.$$

*Proof.* Rearrange Theorem 1. Episode gain lies in $[1-x,x]$, an interval of width $2x-1$, so Hoeffding's inequality bounds $\bar G-\mathbb E[G]$. $\square$

Both bounds are attained by the controller that follows $K$ rules exactly and guesses elsewhere. The episodes must come from independently drawn instances. For one trained agent on one instance, the interval describes that instance alone.

**3. A pass says nothing above its demand.** For every $d$ there is an agent that earns 1 on every task with demand at most $d$, on any number of tasks, and at most $\frac12(1+d/c)$ whenever $c>d$. No test that uses only demands up to $d$ separates it from an agent with full coverage better than chance.

*Proof.* Take the agent that learns the first $d$ distinct rules it meets and guesses elsewhere. At demand at most $d$ it covers every rule, so it behaves exactly like the full-coverage agent and produces the same distribution of results. Any test therefore has equal probability of rejecting either agent. Above $d$, Theorem 1 applies with $K=d$. $\square$

The arguments are elementary. The contribution has to come from the forecasts below.

## Design

Demand takes the values 1, 2, 3, 4, 6 and 12. The decisions, horizon, timetable, evidence draws and payoff are identical at every demand, and an automatic check compares them draw by draw. The **surface control** uses twelve cues that all follow one rule. It has the symbols of demand 12 and the rules of demand 1.

| Split | Families | Use |
| --- | --- | --- |
| Development | sonar, suspension, sources | Tuning at demand 1 and 2, and the pilot |
| Calibration | single, pair, confidence | Forecasts, from demand 4 and below |
| Held out | order, triple, match, crossed, and at least four by outside authors | One final run |

The development families keep the evidence structure of the panel that the original learner passed. Their physics is left out because it only converted a binary choice into a payoff. The four held-out project families were defined before any agent was trained. They share the project's timetable generator, which is why outside families are required. [Specification](coverage_study/FAMILY_SPEC.md)

| Agent | Purpose |
| --- | --- |
| Rule-limited learner, $k\in\{1,2,3,4,6\}$ | Coverage known by construction |
| GRU with PPO | Standard baseline |
| Gated transformer with PPO | Second type of memory |
| GRU with $Q(\lambda)$ | Value-based baseline on fresh episodes, without a replay buffer |
| Four-step window with PPO | Limited memory |
| GRU with PPO and free readings | Separates failing to measure from failing to use |

Each standard agent gets 32 configurations on the development families at demand 1 and 2. Final runs use 10 seeds, 1,024 evaluation episodes and one training budget. The same seed draws the same rules at every demand.

## Forecasts

Two laws are fitted to calibration families only.

- **Capacity.** $G(c)=\frac12(1+\min(K,c)/c)$, with $K$ the median of $(2g-1)c$ over cells below 80% gain.
- **Budget per rule.** $G(c,B)=G(1,B/c)$, read off the learning curve at demand 1. The learning rate falls over the full budget, so an early checkpoint is not identical to a shorter run.

Forecast demands 3 and 4 from demands 1 and 2, and keep the law with the smaller error for all agents. Refit it on demand 4 and below. Forecast gain and the chance of passing, meaning 80% gain, at demands 6 and 12 in every held-out family. An agent that never falls below 80% in calibration gets no forecast. Report it as certified to demand 4 and unknown above. An agent whose mean gain at demand 1 is below 80% gets none either, because forecasting that a guessing agent will guess proves nothing.

The comparisons are a constant 0.50, the agent's calibration mean, a line fitted to its gain against log demand, and a regression on horizon, accuracy, live decisions, measurements, alphabet size and agent. The line and the regression are clipped to between 0.50 and 1. The last comparison is the agent's own mean score on the held-out family at demand 4 and below. It sees held-out data that the forecast does not.

Never use an agent's sensitivity to the latent bits in a cell to forecast that cell. For a binary decision it equals the gain by algebra.

## Tests

1. **Forecast, primary.** Mean absolute gain error is at most 0.08 and at least 30% below the best comparison. The 95% interval for the difference excludes zero when families are resampled. At least two agents must have forecasts.
2. **Demand is causal.** Gain falls by at least 0.15 from demand 1 to 12 for three of the four standard agents, and the surface control recovers at least half of the fall.
3. **Controlled case.** The rule-limited learner earns $\min(k,c)/c$ when it abstains and $\frac12(1+\min(k,c)/c)$ when it guesses, within sampling error in every cell.
4. **A pass can mislead.** Two standard agents pass every held-out family at demand 1 and 2 and differ by at least 0.20 at demand 12.

If test 1 fails and test 2 holds, report the causal result and the certificate without a forecasting claim. If test 2 fails, the claim is wrong. Report that and stop. Do not add agent variants after the freeze.

## State before the pilot

One CPU run per cell, with one seed on the calibration family `single` and 3 million interactions, was used to check that the code can learn. It is not evidence.

| Agent | 1 rule | 4 rules | 12 rules | 12 cues, 1 rule |
| --- | ---: | ---: | ---: | ---: |
| GRU with PPO | 0.99 | 0.81 | 0.50 | 1.00 |
| Four-step window with PPO | 1.00 (1.5M) | not run | 0.51 | 1.00 |

The $Q(\lambda)$ agent reached 0.80 at demand 1 after 2 million interactions. The transformer had not learned after 0.7 million. The default number of parallel episodes and the entropy bonus were changed after the first runs failed to learn at demand 1.

## Stop points

- **After the pilot.** Continue only if at least two standard agents pass at demand 1 and fall below 80% by demand 12 on development families. Use the measured speed to fix the budget. If the full grid does not fit, remove the $Q(\lambda)$ agent first, then reduce to 6 seeds, then remove demand 3. Test 2 then needs all three remaining agents.
- **At the freeze.** `coverage_study.predict` writes the forecasts and locks the code, families, settings and budget. It refuses to run without four outside families. Held-out training refuses to start if any locked file has changed.

## Public benchmark

Count the rules in the usual training and evaluation tasks of XLand-MiniGrid. Meta-train a recurrent agent on tasks with few rules, then evaluate the frozen policy on new tasks with the same number and with more. Record the forecast for the larger tasks first. Rules in this benchmark are chained, so Theorem 1 may not apply, and only the forecast is tested. Its protocol will be registered separately.

## Related work

- [General Scales](https://arxiv.org/abs/2503.06378) rates the demands of test items for language models and predicts their performance from ability profiles, including out of distribution. **This is the closest result and the main risk to novelty.** Its demands are rated by annotation. Here demand is manipulated with everything else fixed, the agents learn by reinforcement, and the certificate follows from a proof.
- [Epistemic POMDPs](https://arxiv.org/abs/2107.06277) explain generalisation failure through uncertainty about the task.
- [Malik et al.](https://arxiv.org/abs/2101.00300) and [Ye et al.](https://proceedings.mlr.press/v202/ye23a.html) prove limits on generalising to unseen environments.
- [POPGym](https://arxiv.org/abs/2303.01859) compares memory agents on partially observable tasks.

These come from searches of titles and abstracts. Read each paper in full, and repeat the search, before the freeze.
