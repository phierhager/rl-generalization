# Command sequences determine whether a sensor wrap can be identified

A wrapped numeric sensor reports a displacement $d_a$ after command $a$ when the reading stays below the modulus and $d_a-M$ when it crosses. Observing both differences for the same command identifies $M$ in this model. With $k$ remaining interior moves, nonnegative displacements and opening reading $w$, a wrap is reachable exactly when $w+k\max_a d_a\ge M$. If this inequality fails for every possible opening, any number of repetitions of the same reset design leaves this wrap test without power. This says which local transition evidence is available under the assumed additive dynamics. [Disclosed recipe law](wide_transfer/live_action_memory_external_tasks.py) · [Original uniform-scout calculation](OFFLINE_RECIPE_WRAP_IDENTIFICATION.md)

The exact calculation uses six independent surfaces per engraving reset. It compares fresh uniform draws at each move, one uniformly chosen command repeated for the entire surface and an equal mixture selected independently for each surface. These probes have matching one-step command marginals. Use the disclosed sensor offset and three mathematical translations by quarter periods with the same physical effects and opens. An informed reference observes the opening and earlier wraps and knows the physical effects. Dynamic programming maximizes its chance of measuring the two displacements of one command. [Exact enumeration](wide_transfer/offline_recipe_probe_excitation.py)

| Added sensor translation | Independent commands | Repeated command | Equal mixture | Informed reference |
| --- | ---: | ---: | ---: | ---: |
| None | 92.41% | 84.23% | 89.03% | 97.87% |
| Quarter period | 1.84% | 25.78% | 14.61% | 70.34% |
| Half period | 17.74% | 36.15% | 27.50% | 84.23% |
| Three quarters | 71.75% | 65.36% | 68.71% | 94.08% |

Probabilities are for four complete scout resets. In each case, the informed reference reaches the upper bound given by the chance of at least one reachable wrap across the 24 surfaces. Repeating commands amplifies excitation in the quarter-period case and reduces it at the original offset. These differences arise before reward is observed. An empirical check can ask whether a probe concentrates enough motion toward plausible boundaries while retaining independent measurements of all commands. The exact comparison grants the within-surface grouping and the local additive sensor law, and measures witness availability before chart fitting, independent gain assessment or safety checks. All 16 rows reproduced byte for byte and the original offset's independent column matched the earlier exact fractions. [Complete results](wide_transfer/offline-recipe-probe-excitation.csv)
