# Attribute near-oracle shortfalls to missing and weak active policies

Fourteen external studies used a common gain snapshot and two registered harm bounds. Their signed tables cover 260 ordinary first-assessment conditions across 52 families. Divide each condition's offered gain by the fraction of draws with an active policy to get mean offered gain among active draws. This quantity includes the operating assignment. Inactive draws earn retreat. [First-assessment roster](wide_transfer/protected-research-ledger.csv) · [Signed condition attribution](wide_transfer/compact-recovery-attribution.csv)

Let $a$ be the observed active fraction and $g$ the mean offered gain as a fraction of the oracle. Giving every inactive draw full oracle gain while leaving active returns in place achieves at most $g+1-a$. Giving every active draw full oracle gain while leaving the other draws at retreat achieves at most $a$. These are optimistic substitutions against fixed observed draws. They neither change the registered qualification nor estimate the causal effect of altering the learner's audit. [Scorer](wide_transfer/live_terminal_repair_study.py) · [Reproduction](wide_transfer/compact_recovery_attribution.py)

| Checkpoint | Conditions with point gain below 80% | Zero draws active | Still short if every inactive draw earned the oracle | Still short if every active draw earned the oracle | Both substitutions separately insufficient |
| --- | ---: | ---: | ---: | ---: | ---: |
| Early | 249 | 128 | 61 | 218 | 30 |
| Sampled late | 235 | 121 | 70 | 193 | 28 |
| Final | 235 | 121 | 70 | 192 | 27 |

Among 80 final gain misses with both registered harm bounds satisfied, 70 would remain below 80% if every inactive draw earned full oracle gain. At that clock each of the 155 conditions missing a harm bound also fell below 80% point gain and had insufficient availability to reach 80% even with perfect active policies. Four conditions reached 80% point gain without a simultaneous gain lower bound of 80%. These results indicate which idealized changes could close each gap. Current audits and protected service still govern any real deployment. [All phase records](wide_transfer/compact-recovery-attribution.csv)
