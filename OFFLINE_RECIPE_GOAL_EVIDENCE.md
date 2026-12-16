# Identify an irreversible objective with a targeted outcome probe

In coupled engraving, two worlds can have the same tool effects and give the same readings after every command while scoring different completed cuts. Before the terminal payoff, every observation history has the same distribution in the paired worlds. A task model can identify each stroke's transition from short observations and still leave the value of completing a recipe unresolved. A behavior log with only idle strokes also gives the same terminal return in both worlds. [Task and observation definitions](wide_transfer/live_action_memory_external_tasks.py) · [Recipe-blind discovery bounds](OFFLINE_ENGRAVING_TERMINAL_SCARCITY.md)

Grant the public recipe decoder and the ability to complete any recipe count vector. The learner knows the effective objective applies an unknown, fixed permutation of the three recipe coordinates. The declared stationary and objective-edited worlds use identity and reversal. The calculation broadens that pair to all six permutations. The four draws underlying each recipe give 81 equally likely recipes before collecting their counts. Of these, 24 distinguish all permutations and 19 each make one particular swap observationally immaterial for the resulting counts. A recipe is available before the four strokes for its surface, and successive recipes are independent. Each probe yields the count of correct surfaces when it misses at most one and a single no-payout category otherwise.

Track which objective laws remain eligible for full or one-miss payoff as the probe chooses what to engrave on each surface. After a protected trial, the recorded recipes, completed counts and payoff category split the compatible objective set. Dynamic programming chooses the change in counts that maximizes the expected value of the resulting evidence. The continuation objective is either normalized gain of the eventual controller or identification of a unique law. The comparison uses exact arithmetic and grants unit grades for completed surfaces in the gain objective. [Exact method](wide_transfer/offline_recipe_goal_evidence.py) · [Tabulated results](wide_transfer/offline-recipe-goal-evidence.csv)

| Complete protected queries | Best final gain, binary payout | Best final gain, graded payout | Best probability of identifying a unique goal, graded payout |
| ---: | ---: | ---: | ---: |
| 0 | 17.15% | 17.15% | 0% |
| 1 | 33.83% | 33.99% | 16.82% |
| 2 | 51.82% | 51.98% | 34.83% |
| 3 | 69.65% | 69.79% | 52.95% |
| 4 | 87.18% | 87.26% | 74.28% |
| 5 | >99.99% | >99.99% | >99.99% |

The gain columns average over equally likely objective permutations. Relabeling the outputs can equalize the expected gain within the declared family. As long as two laws remain compatible, the largest optimal equal-prior gain over any pair is 50.48%. The worst-law gain for each pair is at most that pair's equal-prior gain. A certificate for 80% gain in every compatible permutation therefore needs a unique law in this example. An independent enumeration over actual stroke-count vectors reproduced the two-surface zero-query optimum of $23/81$.

If earlier evidence narrows the edit to identity or reversal, a single protected execution of the unedited recipe at every surface resolves the pair on $1-(19/81)^6=99.9833\%$ of independent histories. One asymmetric recipe leads to a five-surface payout under reversal versus a six-surface payout under identity. Two or more asymmetric recipes lead to zero under reversal. The six-surface and five-surface grades occupy disjoint ranges in the task. This identifies a change in the objective through a terminal comparison in a case where transition revalidation can provide no information about it. The result depends on the recognized recipe and declared permutation family. Gain admission and operating-harm evidence remain separate. [Matched goal tasks](wide_transfer/live_action_memory_external_tasks.py)
