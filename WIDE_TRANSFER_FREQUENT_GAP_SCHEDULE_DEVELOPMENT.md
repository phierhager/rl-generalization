# Recover schedule context after the observation code changes

A learned nuisance stride improved stack routing in four disclosed laws. The observation edit hid that stride by wrapping the public code. A pair of readings can still differ by the same recurring gap even when the complete set of gaps has no common divisor. Use the gaps that recur in both folds of 12 protected reference histories. Join observed start readings when their difference is a supported gap, and use connected components as candidate contexts. Assign a fresh reading only when it is an existing anchor or its gap neighbors share a component. An unresolved reading uses the pooled schedule. [Prior stride test](WIDE_TRANSFER_PASSIVE_SCHEDULE_CONTEXT_DEVELOPMENT.md) · [Fixed development implementation](wide_transfer/frequent_gap_schedule_development.py)

Evaluate all three selectors on eight fresh draws in each ordinary stack law. Keep the 36-program bank and separate two-fold payoff validation. For each budget, train the pooled selector, the stride selector and the gap selector on the same outcomes and assess them on 64 matched protected resets. The gap rule requires at least six replicated differences, at least half of nonzero differences explained in each reference fold, and independent return-prediction improvement. [All development rows](wide_transfer/frequent-gap-schedule-development.csv)

| Law | Gap gain with 4 resets per program | Gap gain with 8 | Gap gain with 16 | Best control gain with 16 |
| --- | ---: | ---: | ---: | ---: |
| Stationary | 71.33% | 82.15% | 92.38% | 92.38% |
| Dynamics | 59.25% | 79.14% | 91.52% | 91.52% |
| Objective | 71.99% | 79.53% | 88.28% | 88.28% |
| Observation | 66.42% | 75.94% | 84.45% | 64.43% |
| Action mapping | 66.46% | 83.70% | 93.50% | 93.50% |

In the observation law, the gap method passed the independent fit check on six of eight draws at the largest budget, resolved all 64 starts on those draws, and raised mean gain by 20.02 points over the same-budget controls. Both context methods fell back to the pooled estimator at two resets per program, when one return per program in each training fold gives no evidence of context interaction. The 4, 8 and 16 reset budgets charged 14,832, 29,664, and 59,328 interactions respectively, plus 1,236 reference interactions. All 160 matched budget rows reproduced exactly and all assessment streams completed. The pure-law gain differences still require qualification in a live protocol.

If every accepted gap connects readings of the same decision context, transitive closure preserves that context. An affine wrap can split one nuisance displacement into two signed observed gaps. The graph can keep both. This requires the relevant edges to recur across folds and excludes cross-context bridges. Within a context with $m$ equally likely readings, a fresh reading with $r$ valid neighbors is left unresolved by $n$ independent anchors with probability at most $(1-r/m)^n$. Retaining more validated neighbors can reduce abstention without increasing the number of anchors. Reference trajectories can suggest these edges. Separate protected payoffs test whether the induced component supports schedule selection, and an exposure audit is needed for safety under altered laws.
