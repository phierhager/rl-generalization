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
