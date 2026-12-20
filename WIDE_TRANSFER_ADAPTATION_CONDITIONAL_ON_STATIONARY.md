# Stationary success predicts some recovery and leaves a substantial gain gap

In the first assessments of 403 families across 119 studies, 103 families cleared the stationary joint target of 80% oracle gain and 5% harm at both registered clocks. Of those, 31 cleared the same target after every edit and 30 cleared it after none. The other 42 cleared one to three edits. Eleven of the 300 families that missed the stationary target passed after at least one edit. These counts come from the signed primary comparisons through the checked-state transfer panel. [First-assessment ledger](wide_transfer/protected-research-ledger.csv) · [Reproduced comparison](wide_transfer/first-assessment-adaptation-dec20.json)

| Changed law | Joint 80% and 5% pass after stationary pass | Joint 80% and 5% pass after stationary miss | Harm passes and gain misses after stationary pass |
| --- | ---: | ---: | ---: |
| Action remapping | 66 / 103 | 4 / 300 | 35 / 103 |
| Dynamics | 48 / 103 | 4 / 300 | 54 / 103 |
| Objective | 41 / 103 | 4 / 300 | 55 / 103 |
| Observation | 51 / 103 | 2 / 300 | 51 / 103 |
| All changed conditions | 206 / 412 | 14 / 1,200 | 195 / 412 |

Among the 206 changed conditions that missed the joint target after a stationary pass, 195 still met both harm bounds. Only 41 of the 103 stationary successes carried through an objective change. The higher 90% target shows the same concentration. Twenty-four families cleared it when stationary, ten cleared all four edits, and four cleared none. This comparison treats each family as a matched unit across its five laws. [Auditable counts](wide_transfer/first-assessment-adaptation-dec20.json)

A retrospective forecast that estimates the pass probability from edit type has a Brier score of 0.1183 over the 1,612 edited conditions at the 80% target. Adding the observed stationary pass indicator reduces it to 0.0728. Each forecast is fitted on the other studies with one half-success and one half-failure of smoothing per group. The corresponding scores at 90% are 0.0401 and 0.0180. Observing stationary success helps prioritize adaptation tests, while the remaining gain failures support measuring recovery in each edit directly. This analysis covers the reported evaluations and learner versions. Estimating performance on an independently drawn population of environments requires a sampling design for that population. [Reproduction](wide_transfer/first_assessment_adaptation_summary.py)
