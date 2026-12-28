# Aim some probes at outcomes every retained goal predicts will fail

Two disclosed motion primitives provide a sparse terminal goal query. The true goal is a position, and a trajectory succeeds only inside a position tolerance and below a speed limit. The learner considers four possible goal positions. It uses a locally switching forecast to choose an eight-command path and uses the realized terminal reading and binary label to update goal compatibility. In the masked condition, the terminal reading keeps position and omits speed. A negative result near a candidate goal then leaves both excessive speed and an incorrect goal plausible. [Motion and probe implementation](wide_transfer/motion_goal_evidence_development.py)

## Why gain-seeking probes miss a structural error

With full terminal readings and 12 probes, disagreement among compatible goals identified all 128 in-class goals across rail and slosh. Uniform plans identified 52 of 128. The same disagreement strategy rejected all 32 midpoint goals omitted from the model when the speed reading was available. Under masking, probing among compatible goals still identified 113 of 128 in-class goals, while ruling out just 2 of 32 outside goals. Uniform plans ruled out 20 of those 32 outside goals. The goal-seeking plans concentrated evidence around the assumed objectives, and missed the locations that could falsify them.

## A planned counterexample test

A separate draw set used three goals in the gaps between the four modeled goals. It ran all 12 probes before reporting results and required two positive observations to confirm any singleton hypothesis. The challenge arm used every third probe to target the midpoint of a gap, cycling through gaps without knowledge of the active goal. This supplied trajectories where a positive outcome could contradict every retained goal. Both arms received the same interaction allowance.

| Terminal evidence and outcome | Probes at compatible goals | Probes at compatible goals and in the gaps |
| --- | ---: | ---: |
| Full readings, in-class goals identified | 127 of 128 | 121 of 128 |
| Full readings, outside goals rejected | 96 of 96 | 96 of 96 |
| Masked readings, in-class goals identified | 119 of 128 | 113 of 128 |
| Masked readings, outside goals rejected | 30 of 96 | 78 of 96 |
| Masked readings, outside goals incorrectly identified as in-class | 12 of 96 | 5 of 96 |

The remaining false identifications occur when a positive outcome can be explained by an in-class goal. A finite set of binary terminal labels can leave distinct goal positions compatible, even after an experiment targets counterexamples. Targeting gaps improves structural checks with the same budget, at the cost of fewer observations near the true goal in ordinary cases. This is a disclosed goal-identification experiment with supplied motion coordinates and an assumed capture payoff shape. It gives no deployment harm bound. [Original identification outcomes](wide_transfer/motion-goal-evidence-dec14.csv) · [Fresh falsification outcomes](wide_transfer/motion-goal-falsification-dec14.csv)
