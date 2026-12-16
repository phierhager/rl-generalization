# Terminal-only engraving rewards make random discovery rare

Each surface in the external engraving task has four irreversible strokes. A recipe counts four independent draws from the three productive strokes. Each stroke removes material from two coupled depth coordinates. The depth map is invertible in both dynamics laws, so a surface reaches its target exactly when its issued stroke counts match the recipe and all four strokes are productive. At least five of the six surfaces must match to earn any terminal gain. [Sealed engraving task](wide_transfer/live_action_memory_external_tasks.py)

For count vector $c$ with $\sum_i c_i=4$, let $m(c)=4!/\prod_i c_i!$. The recipe has probability $m(c)/3^4$. With uniform actions over the same three productive strokes, the probability of a count match is $\sum_c m(c)^2/9^4$. If the uniform policy can also idle, the denominator becomes $12^4$. Even the best fixed plan that ignores the observed recipe has per-surface success at most $\max_c m(c)/3^4$. Future recipes are independent, so conditioning on earlier blind outcomes cannot increase that maximum.

| Recipe-blind policy | Surface success | Positive terminal return | Independent episodes for 80% discovery |
| --- | ---: | ---: | ---: |
| Uniform with idle | 3.08% | 0.000016% | 9,906,996 |
| Uniform productive strokes | 9.74% | 0.00483% | 33,314 |
| Best fixed stroke counts | 14.81% | 0.03753% | 4,288 |

With a per-surface success rate $p$, independent surface errors, and at most one miss, the terminal positive rate is $p^n+n(1-p)p^{n-1}$ for $n$ surfaces. Granting full credit to every completed surface, expected gain is $p^n+(n-1)(1-p)p^{n-1}$. At six surfaces the 80% and 90% expected gain targets require at least 88.82% and 93.48% per-surface success, respectively. The corresponding thresholds at twelve surfaces are 93.77% and 96.17%. The actual bounded payoff weights lower gain slightly. These calculations use the registered task law and no scientific outcomes. [Exact discovery calculations](wide_transfer/offline-engraving-terminal-scarcity.csv) · [Accuracy thresholds](wide_transfer/offline-engraving-accuracy-thresholds.csv) · [Reproduction](wide_transfer/offline_engraving_terminal_scarcity.py)

The useful evidence in this task is largely available before a positive terminal payout. The public depth changes reveal the effect of a stroke, and a feasible local recipe plan can be tested through its resulting depths. After an objective change, these transition observations still leave open which recipe the terminal score values. Separating those hypotheses is a distinct requirement from discovering the stroke effects. [Registered ordinary changes](WIDE_TRANSFER_LIVE_ACTION_MEMORY_EXTERNAL.md)
