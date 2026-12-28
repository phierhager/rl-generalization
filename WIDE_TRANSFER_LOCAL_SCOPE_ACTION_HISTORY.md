# Executed-action history under a shared observation guard

In the previous protected phase control comparison, a fit given the public witness's action labels reached 46.23% of oracle improvement. The witness reached 80.11% under the same guard. The original learner retained the current reading and decayed readings. The phase system evolves in response to executed actions between intermittent public observations. This comparison tests whether adding executed-action history narrows the measured capacity gap and whether the same features help a learner that receives terminal returns alone. [Verified credit comparison](WIDE_TRANSFER_LOCAL_SCOPE_FIRST_ASSIGNMENT_CREDIT_RESULTS.md)

## Matched comparison

- Use the disclosed phase observation, packet observation and Garnet action conditions on fresh draws 2318600 through 2318855. The two comparison conditions exercise partially observed packet control and fully observed native control. Reserve draw 2318599 for engineering and partition the scored draws into eight shards per condition.
- Share 96 repeated-randomization training episodes, the same authorized commands, the expanded 96-plus-recurring vocabulary and local reading guard, the reference controller, and 64 independent matched assessment episodes per fit. Match the guarded and full witness rolls, training interaction charge, and reading vocabulary exactly. Record charged calibration and assessment interactions.
- Keep the original current-reading and two decayed reading features. Append one-hot indicators for the preceding four executed commands and two exponentially decayed signed sketches of preceding reading-command pairs. Each sketch has 32 coordinates and uses the same frozen hash table generator across tasks. Scale the appended features by one half. Start each episode with empty action memory. At every decision update from completed commands and public readings available before that decision. Treat reading symbols and command names categorically. The terminal learner receives no decoder, action labels or underlying state.
- Fit both representations to the original repeated-command terminal contrast or to the same frequency-weighted public-witness action labels on the same source histories. Preserve horizon normalization, centering, ridge penalties and greedy policy selection. Teacher supervision measures representation capacity under a particular source distribution. The prior negative result applies to the first-assignment objective.

## Frozen outcomes

Report oracle-normalized improvement above the common reference. Use the independent draw as the unit and simultaneous two-sided bounded-mean intervals across all 27 condition-statistic combinations. Record both gains and paired differences for each learned representation and supervision source, the guarded and full witnesses, and the action-history teacher's difference from the guarded witness.

- Teacher recovery in phase control requires a paired improvement lower bound of at least ten points and a lower bound on the difference from the guarded witness of at least −5 points.
- Terminal recovery in phase control requires at least 80% oracle-normalized improvement by the lower bound and a paired improvement lower bound of at least five points.
- Preservation in both comparison conditions requires lower bounds on the teacher and terminal differences of at least −5 points. A study pass requires both phase outcomes and preservation. Report the teacher's separate 80% gate and the full-witness 95% gate in each condition.

This development comparison uses families disclosed by prior results. The protected evaluations measure capacity and terminal credit under their shared observation guard. Ordinary deployment risk and transfer to new families require a prospectively frozen external study. [Workflow](.github/workflows/wide-transfer-local-scope-action-history.yml)
