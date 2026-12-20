# What changed in the near-oracle casting result

Replaying the first eight authenticated histories under each ordinary law recovered all 40 final inventory policies. The replay matched each original trace exactly. Sixteen newly seeded, fully protected ordinary assessments per policy gave 640 separate trajectories. All 13,440 stock-producing decisions had a raw reading–command match and a projected physical-effect match in the protected evidence recorded by the final policy's admission. The simulator's stock and charge successor fell within the admitted effect set at each of those decisions. The assessment excludes commands that spend no charge or produce no additional stock and counts productive individual choices. [Matched replay records](wide_transfer/casting-decision-support.csv) · [Audit implementation](wide_transfer/verified_casting_decision_support.py)

| Ordinary law | Replayed policies | Productive decisions | Absent from current-law fitting resets | Absent from all captured evidence by admission |
| --- | ---: | ---: | ---: | ---: |
| Stationary | 8 | 2,688 | 0 | 0 |
| Dynamics | 8 | 2,688 | 0 | 0 |
| Observation | 8 | 2,688 | 0 | 0 |
| Command remapping | 8 | 2,688 | 0 | 0 |
| Objective | 8 | 2,688 | 2,688 | 0 |

The objective-edit controller carried a pre-edit policy with no current-law fit. The final policies in the three freshly fitted edit cells had all productive choices in their own current-law fitting data. The wider evidence also includes protected selection and admission checks completed before release. The unit of support is an individual stock-producing decision. Every replayed controller averaged approximately 99.25% of oracle gain before applying the study's fixed operating allocation. [Signed held-out comparison](WIDE_TRANSFER_LIVE_INVENTORY_SCOPE_TRANSFER_EXTERNAL_RESULTS.md)

## Check whether the objective changes the optimal decision

Exact enumeration recovers the simulator's stock oracle under both laws. At the registered thermal charge of five, there is a common optimal stock, `(4, 4, 4)`, in each profile. The same feasible plan fills all grades and leaves two charge units. The target weights change, and all of them still value the filled stock most. Thus the 94.29% operating gain after the objective edit demonstrates retention across an edit with a shared optimum. At charges three and four the objectives also share an optimum in every profile. [Exact reachable stock calculation](wide_transfer/casting-objective-difficulty.csv) · [Enumeration code](wide_transfer/casting_objective_difficulty.py)

At charge two the old and new optimal stocks differ in two profiles. In each of those, even the best old-optimal stock gets 42.86% of the new optimum. Over uniform profiles, the upper value of a stationary-optimal policy under the new weights falls to 61.90%. The scarce variant creates a direct test of whether independent return checks can reject the old target and enable a better one. On a new objective benchmark, a shared-optimum check can distinguish conditions that require new decisions from conditions that test retention. [Fresh disclosed test](WIDE_TRANSFER_CASTING_OBJECTIVE_CONFLICT_DEVELOPMENT.md)
