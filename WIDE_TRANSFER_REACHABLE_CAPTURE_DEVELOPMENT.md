# Learn where to capture within the reachable region

In the registered rotating-flow experiment, the motion learner found usable local dynamics and offered policies on nearly every draw. The best final gain was 41.51% of oracle improvement. The disclosed follow-up expands the target menu from settled states to states reachable in six steps. Its mixed menu improved gain in four ordinary flow laws and preserved or improved gain in the disclosed trailer and slosh comparisons. The masked flow and slosh laws still yielded no checked full-state chart. [Held-out rotating-flow results](WIDE_TRANSFER_OBSERVED_DYNAMICS_EXTERNAL_RESULTS.md)

Both learners use the same protected scouting and motion-fit records. When the checked model supports motion in two directions, enumerate six-step endings from its estimated reference state and spread at most 16 targets over that region. At a cue, use observed motion to steer toward a chosen target before the irreversible latch. Estimate terminal credit from the observed states where latches occurred, using a smooth additive fit across cues and two estimation folds. The mixed learner allocates 64 protected goal-fitting episodes across settled and transient controllers. It uses 20 separate return checks to switch to the transient choice only when its measured advantage over the settled choice exceeds five percentage points of the return scale. Both methods then apply the same independent entry audit and assess the released policy on fresh resets. If the motion model gives insufficient two-direction spread, the mixed learner uses the settled procedure on the full budget. [Learner](wide_transfer/reachable_capture.py) · [Comparison](wide_transfer/reachable_capture_development.py)

| Disclosed family and law | Settled gain | Mixed-menu gain | Transient choices / 16 |
| --- | ---: | ---: | ---: |
| Rotating flow, stationary | 42.76% | 72.84% | 15 |
| Rotating flow, altered dynamics | 34.47% | 61.36% | 15 |
| Rotating flow, revised objective | 42.78% | 67.34% | 15 |
| Rotating flow, action exchange | 42.63% | 68.44% | 15 |
| Rotating flow, masked observation | 0.00% | 0.00% | 0 |
| Slosh, stationary | 81.71% | 84.31% | 1 |
| Slosh, altered dynamics | 74.85% | 74.85% | 0 |
| Slosh, revised objective | 82.40% | 84.73% | 3 |
| Slosh, action exchange | 87.28% | 91.29% | 2 |
| Slosh, masked observation | 0.00% | 0.00% | 0 |

The trailer used the settled procedure in every mixed-menu draw and reproduced gains of 90.03%–91.30% across its five laws. In the preceding comparison, replacing the settled menu entirely yielded zero trailer candidates and lowered slosh gain, reaching 5.18% after its dynamics edit against 61.32% for settled targets. For rotating flow the isolated transient menu earned 64.72%–75.05% across its four full-state laws. This isolates choice of targets as a source of gain when the fitted motion chart is already usable. Independent full-state inference and transfer through arbitrary observation changes remain open in this study.

Use 16 paired draws per family and law. The isolated comparison uses draws 2100700–2100715 and the mixed comparison uses 2100720–2100735. Independent executions reproduced the 480 isolated outcome records and the 480 mixed records, with zero raw losses in the fresh assays. These were disclosed snapshots with short entry screens and fresh assessments. Their sample and reset schedule leave the registered simultaneous 5% harm and broad 80% gain criteria unresolved. [Isolated records](wide_transfer/reachable-capture-isolated-dec14.csv) · [Mixed records](wide_transfer/reachable-capture-portfolio-dec14.csv)
