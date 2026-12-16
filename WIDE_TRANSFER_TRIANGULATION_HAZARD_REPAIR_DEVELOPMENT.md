# Repair after rejecting a structural model

The preceding matched-log comparison exposed a hidden weak-hub failure and correctly withdrew the original candidate. This reduced follow-up asks how much gain and displacement can be recovered. Start from 36 fresh trajectories within the logging rule and use up to eight protected candidate checks. After a detected failure, compare withdrawal, retaining only the logging scope, and fitting new hazard hypotheses with either uniform or targeted protected checks. The logging scope permits at most three internal chords incident to any vertex. [Matched-log result](OFFLINE_TRIANGULATION_STRUCTURAL_FALSIFICATION.md) · [Repair implementation](wide_transfer/triangulation_hazard_repair_development.py)

The repair class assigns a raw loss when enough chords meet at a vertex below an unknown weight threshold. Retain thresholds consistent with the complete-plan observations. The targeted rule prioritizes checks that distinguish compatible thresholds and could change the best currently safe decision. Choose a tree safe under all remaining hypotheses. Evaluate a single frozen policy on 72 fresh independent audit contexts and require a one-sided conditional harm upper bound of 5% and a lower gain bound of at least 0.02 over retreat, each using a 2.5% tail. A second adverse law adds overload from two high-weight hubs while preserving the original restricted logs. It lies outside the repaired hazard class. [Disclosed comparison](wide_transfer/triangulation-hazard-repair-development-dec14.csv)

| Law and post-failure rule | Approved fits / 16 | Oracle gain including withdrawal | Outside-logging deployments | Assessment harms / deployments |
| --- | ---: | ---: | ---: | ---: |
| Stationary, targeted rule | 16 | 100.00% | 1,168 | 0 / 1,536 |
| Weak hub, withdrawal | 0 | 0.00% | 0 | 0 / 0 |
| Weak hub, retain logging scope | 16 | 98.62% | 0 | 0 / 1,536 |
| Weak hub, uniform repair | 16 | 99.51% | 158 | 0 / 1,536 |
| Weak hub, targeted repair | 16 | 99.20% | 100 | 0 / 1,536 |
| Two hubs, retain logging scope | 16 | 98.62% | 0 | 0 / 1,536 |
| Two hubs, uniform repair | 8 | 49.08% | 62 | 6 / 768 |
| Two hubs, targeted repair | 14 | 86.31% | 70 | 4 / 1,344 |

In the weak-hub law, targeted repair used 27 protected repair checks with 22 raw losses. Uniform repair used 128 checks with 32 raw losses. The separate release audit observed zero raw losses in that law across all admitted methods. Targeted repair reopened decisions outside the logging support for a 0.58-point gain above the logged-scope policy. In the two-hub law, that policy offered more gain and fewer observed losses than either repair rule. The audit rejected two targeted repairs and eight uniform repairs. The 16 fitted policies in each arm share the same 96 assessment contexts, so aggregate harm counts are descriptive.

The initial probe sees a failure under both adverse laws, and the additional audit can reject repairs with unresolved harm. The experimental audit compares with retreat. Evidence that a repair improves over a still-useful supported policy would require a direct comparison against that policy at the decisions where they differ. [All fitting, audit and assessment results](wide_transfer/triangulation-hazard-repair-development-dec14.csv)
