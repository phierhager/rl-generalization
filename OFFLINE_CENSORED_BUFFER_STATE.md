# Executed commands resolve decision ambiguity under buffer censoring

In the registered buffer observation edit, many readings give the total of two ordered queue loads along with the current arrival and target. Among the 66 masked reading types consistent with more than one ordered state, 52 admit no universally optimal command. In the most ambiguous type, with six items and both arrival and target on the left, the best single command guarantees 31.41% of the full-state immediate credit. Randomizing increases this worst-case credit to 53.02%. These are exact local calculations under the registered task law with the payoff multiplier held at one. [Task registration](WIDE_TRANSFER_LIVE_ACTION_HISTORY_SCOPE_TRANSFER_EXTERNAL.md) · [All reading types](wide_transfer/buffer-censored-decision-diagnostic.json)

With a known update law, an earlier reveal, subsequent arrivals and executed commands recover both queue loads. The next masked reading can check the predicted sum. For an example, start with a revealed load of zero on the left and six on the right. A middle arrival followed by keeping the queues leaves them at zero and six. The same arrival followed by swapping gives six and zero. Both have total six. With a middle arrival and the left target at the next step, serving the right queue is optimal in the first state and swapping is optimal in the second. The past executed command identifies which decision is relevant.

To evaluate one-step probes, enumerate the possible next loads after each command and partition them by the next censored total. Across all possible next arrivals and targets, require one optimal next command per resulting partition. This resolves the next choice in 16 of the 52 initially ambiguous reading types and both next loads in 12. In 12 types there is a resolving probe that also guarantees at least 80% of the current immediate credit. This measures the decision information available through one command in the censored law. It isolates a role for retained state across multiple steps. Independent enumeration checked all 66 mixture optima and all 264 next-state partitions. [Reproduction](wide_transfer/buffer_censored_decision_diagnostic.py)

## Information retained over several decisions

Under the known update law, track the set of possible ordered loads for each finite history. A reveal sets the possible loads to the revealed state. A masked observation filters the reachable loads by their total. With executed commands available, a step propagates the set through the recorded command. With commands withheld, it propagates through every available command. Use a stationary scout with independently uniform arrivals and commands, and measure the conditional results at censored endpoints. [Exact distribution propagation](wide_transfer/buffer_censored_history_bound.py)

| Retained past steps | A common optimal command using readings only | A common optimal command using readings and actions | Guaranteed immediate credit with readings only | Guaranteed immediate credit with readings and actions |
| --- | ---: | ---: | ---: | ---: |
| 0 | 3.47% | 3.47% | 74.33% | 74.33% |
| 2 | 27.81% | 72.75% | 83.10% | 93.35% |
| 4 | 31.14% | 91.23% | 84.38% | 98.05% |
| 8 | 31.94% | 98.94% | 84.70% | 99.80% |

Four steps with executed commands uniquely identify both actual loads at 88.94% of censored endpoints. Four steps of readings alone identify them at 21.08%. The calculation applies the exact update law to those histories. It gives a reference for the information present in four-step history features and for the decision quality an update rule must recover from them. An independent path enumeration agreed at depths zero through two, and the complete output reproduced byte for byte. [History calculations](wide_transfer/buffer-censored-history-bound.json)

## Learn the update while retaining decision-relevant ambiguity

Use the supplied reading layout to label only the states at actual reveals. Fit separate transitions by public input and executed command, retaining every coordinate permutation and clipped coordinate translation consistent with adjacent reveals. During a censored interval, propagate the entire possible state set and use each observed total to discard incompatible states. A tabular comparator reuses directly observed transitions and keeps the entire grid when an effect is unseen. Score the resulting possible state sets with the supplied local payoff function on 48 other logged episodes. [Set-valued update fit](wide_transfer/checked_grid_effects.py) · [Engineering procedure](wide_transfer/buffer_bounded_effects_development.py)

| Fitting resets | Estimator | Censored decisions with a uniquely recovered state | Censored decisions with a common optimal command | Guaranteed immediate credit |
| --- | --- | ---: | ---: | ---: |
| 16 | Checked bounded updates | 77.74% | 85.78% | 96.85% |
| 16 | Recorded transitions | 5.41% | 7.12% | 74.59% |
| 48 | Checked bounded updates | 99.25% | 99.67% | 99.97% |
| 48 | Recorded transitions | 13.93% | 15.73% | 76.57% |

With 16 fitting resets, 83.37% of the selected commands at censored decisions had no directly observed revealed transition for the true state and public input. Every actual validation state stayed compatible. When the dynamics edit was introduced at arbitrary steps on the same fixed action streams, the bounded update detected all 48 edits, with a mean delay of 6.42 interactions. The table detected 19. The 16-reset fit used 2,224 charged interactions, and the scorer exhaustively checked every transition in the protected law. [Complete results](wide_transfer/buffer-bounded-effects-disclosed-engineering.json)

An unwrapped integer-layout search recovered the same coordinates from raw buffer readings at every fitting budget. It searched grid size, context blocks, offset and spacing. It fitted transitions on the first half, required compatible predictions on the second half and declined ambiguous layouts. At 16 resets it identified the seven-by-seven grid and six contexts, then refitted the update on the qualifying layout. Every coordinate on the 48 separate assessment episodes agreed with the supplied decoder, and the learned transition set attained the same 96.85% guaranteed immediate credit. The same layout search declined the two disclosed packet and thermoelastic controls. The local payoff remains supplied for this comparison. [Raw layout comparison](wide_transfer/buffer-grid-readout-disclosed-engineering.json) · [Readout learner](wide_transfer/checked_grid_readout.py)

## Fit terminal payoff and compare support rules

On one disclosed fit with 96 protected resets, the learner recovered the grid and fitted a payoff score from terminal episode returns. The score is linear in per-context successor-state features and a command effect. When possible successor states vary, the policy scores a command by its lowest fitted value over those states. The six arms share 96 independent matched protected assessments. The grid arms use the same readout, transition set and payoff score. [Payoff and guard](wide_transfer/checked_grid_return.py) · [Matched evaluation](wide_transfer/buffer_grid_return_development.py)

| Policy and support rule | Protected gain | Decisions at unseen reading–action pairs |
| --- | ---: | ---: |
| Action history | 87.18% | 0.038% |
| Learned grid with raw-reading support | 86.19% | 0.008% |
| Learned grid with repeated successor support | 94.34% | 0.581% |
| Repeated successor support for both commands | 67.13% | 0.317% |
| Repeated successor support with independent reference-update agreement | 72.65% | 0.476% |
| Learned grid with unrestricted support | 94.93% | 0.596% |

The successor guard preserved 94.34% gain using 402 recurrent context–successor directions. Exact reference-destination recurrence removed useful decisions. Checking the reference transition in both fitting halves recovered 5.52 points of that loss. This comparison measures policy quality within the protected law and locates the cost of requiring evidence for both commands. The successor rule still needs a separate audit of complete-policy advantage over the reference and a current bound on harm before operational release. All six engineering arms reproduced byte for byte. [Complete engineering results](wide_transfer/buffer-grid-return-disclosed-engineering.json)

## Measure episode exposure before withholding a risky deviation

A small fraction of decisions outside raw support can expose many episodes. For the same disclosed buffer fit, compute the first-visit probability of every unseen reading–command pair using the exact protected simulator. The closed-loop state records the actual loads, the controller's feasible loads and the previous target. If an alternative leaves all other pairs unchanged and makes its selected pair terminal and harmful, the chance of harm equals that pair's first-visit probability. Such an alternative agrees with all finite fitting trajectories. Under a class that can alter several pairs, use the probability of hitting any pair in the class. [Exact propagation](wide_transfer/buffer_grid_first_visit.py)

| Closed-loop policy | Protected oracle gain | Worst single unseen pair, conditional exposure | Any unseen pair, conditional exposure | Pairs with more than 5% exposure |
| --- | ---: | ---: | ---: | ---: |
| Repeated successor support | 94.62% | 33.03% | 51.76% | 1 |
| Withhold the highest-exposure pair | 94.31% | 2.71% | 27.51% | 0 |

When the raw pair with reading 17627 and command 2 would be chosen, the second policy keeps both queues and updates its state from that executed command. Future visits are recomputed under the resulting policy. Conditioning is on episodes with any nonreference command. Both policies expose more than 99.99999% of episodes. The 2.71% bound applies to a single unseen exception in a known benign transition law. If any subset of the remaining absent pairs could change, the corresponding worst-case exposure is still 27.51%. The simulator supplies these probabilities. An operational certificate would need independent evidence for the scope restriction and for the nominal first-visit probabilities. [Complete diagnostic](wide_transfer/buffer-grid-first-visit-disclosed-engineering.json)
