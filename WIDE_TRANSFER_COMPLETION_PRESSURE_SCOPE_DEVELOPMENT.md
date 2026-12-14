# Check the action patterns a repaired policy can execute

Noisy fault localization recovered 90.04% of oracle gain in interval subdivision but missed losses on four of 24 assessed fit draws. Explaining the past failures left some action histories of the repaired controller untested. This disclosed follow-up checks those reachable histories before release. The same mechanism can yield a narrower set of permitted plans when some histories remain unresolved. [Paired stochastic localization](WIDE_TRANSFER_COMPLETION_DIRECTION_REPAIR_DEVELOPMENT.md#retain-plausible-triggers-when-pressure-is-intermittent)

Use fresh idle previews to observe the corrected controller's possible programs. For each new three-command pattern found on those programs, allow it in a released plan only after a clean independent pressure test. Forbid detected patterns and compile new candidate programs under the restrictions. A separate exact-policy pressure and gain audit still governs release. An intermittent simulated fault activates with probability 20% on an independent reset. The fault is allowed to depend on a three-command pattern. A fourth-order control tests the limit of that hypothesis. [Procedure and rosters](wide_transfer/completion_candidate_scope_development.py)

| Fresh triple-fault comparison | Scope-checked gain | Scope-checked losses / 2,304 | Previous localization losses / 2,304 | Median single-pattern probe interactions |
| --- | ---: | ---: | ---: | ---: |
| Subdivision | 89.86% | 0 | 8 | 60,268 |
| Coalescence | 99.95% | 0 | 0 | 18,596 |

Checking the complete reachable scope avoided measured losses in the fresh cohort 443500–443523 and cost substantially more than localizing the earlier failures. In subdivision the localization comparator recovered 90.24% gain at 5,836 median probe interactions, with losses on three of 24 draws. Coalescence had the same 99.95% gain in both arms. [Fresh candidate scope results](wide_transfer/completion-candidate-scope-dec14.csv)

## Combine compatible pressure tests before spending on individual patterns

A second comparison uses cohort 443600–443623. Run several isolated patterns in one reset, separated by an idle command so that no unintended three-command pattern is created at a boundary. A group that stays clean qualifies every member under the tested class. Split a group that exposes a loss and independently retest each half. With 27 possible patterns, at most 54 group tests are needed across disjoint classified sets. Under the assumed 20% minimum detection probability, 32 independent clean resets per group give an upper missed-pattern probability of at most $54(1-0.2)^{32}<0.05$ across these tests. The assumption requires that a susceptible pattern keeps its detection power in a group. Exact-policy auditing still tests the controller as a whole. [Group procedure and audit](wide_transfer/completion_candidate_scope_development.py)

| Triple-fault family | Median independent-probe interactions | Median grouped-probe interactions | Gain in both arms | Assessment losses in either arm |
| --- | ---: | ---: | ---: | ---: |
| Subdivision | 63,184 | 27,168 | 89.62% | 0 / 2,304 |
| Coalescence | 18,702 | 3,809 | 99.96% | 0 / 2,304 |

All 24 draws per triple-fault family released in both arms. Both methods withheld all 48 fourth-order draws following the independent candidate audit. In fourth-order subdivision, the grouped survey spent 6,912 median probe interactions, down from 65,772. Grouping reduces the cost of verifying candidate-relevant scope under a testable fault model. The comparison leaves 27,168 probe interactions alone in triple-fault subdivision, which still conflicts with a short recovery window. The active external learner and its settings remain frozen. [All paired grouped outcomes](wide_transfer/completion-candidate-groups-dec14.csv)
