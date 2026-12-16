# Compare a new repair with the certified incumbent

The disclosed event search found candidates that passed the raw gain and harm tests against retreat and delivered less gain than the incumbent. Compare the two gain references directly while keeping the same harm definition and evidence allowance. [Earlier event comparisons](WIDE_TRANSFER_SHARED_EVENT_BANK_DEVELOPMENT.md)

In a separate strided archived cohort, use 48 protected rollouts of the wider event bank to nominate a replacement. Verify the incumbent in the current law. Randomize complete independent resets between the proposed policy and either retreat or that verified incumbent. Require gain of 0.02 over retreat or 0.005 over the incumbent. Both methods apply the same unconditional raw harm test and the same conditional raw harm test on changed decisions relative to retreat. A failed replacement retains the verified incumbent. [Implementation](wide_transfer/incumbent_event_audit_development.py)

| Dynamics family | Eligible draws | Retreat comparison gain share | Incumbent comparison gain share | Mean replacement audit interactions, retreat / incumbent |
| --- | ---: | ---: | ---: | ---: |
| Nine Men’s Morris | 17 | 79.00% | 79.41% | 8,582 / 14,952 |
| Shaded photovoltaics | 17 | 62.26% | 63.81% | 9,188 / 16,020 |
| Correlated retention | 18 | 67.13% | 68.39% | 9,636 / 15,664 |

The retreat comparison approved all 12 nominated dynamics replacements. The incumbent comparison declined all 12 and kept the previously verified controller. In the misdirected conditions, the retreat comparison accepted 19 replacements. The incumbent comparison accepted one and improved the photovoltaic gain point by 0.91 oracle percentage points over retaining its incumbent. Every assessed method had zero raw losses in fresh episodes under released policies. The incumbent comparison protected existing gains at additional audit cost. Useful replacements still need a proposal and evidence with enough gain to pass the comparative test. [All comparison cells](wide_transfer/incumbent-event-audit-development.csv)

## Stop a comparison when the gain test can no longer pass

On another disclosed cohort, stop early if randomized outcomes after the first disagreement provide evidence of negative incumbent-relative gain. The test centers both possible outcomes on the same forecast, computed from earlier incumbent episodes. The earlier actions coincide at these comparisons, so observations with a disagreement can support a test of the relative sign. Also stop when even the largest permitted future scores would fall short of the original gain threshold. Keep the same release requirements and audit cap. [Stopping rule](wide_transfer/incumbent_event_audit_development.py)

| Dynamics family | Nominated replacements | Mean incumbent comparison interactions | Mean interactions with early rejection |
| --- | ---: | ---: | ---: |
| Nine Men’s Morris | 6 | 14,952 | 6,909 |
| Shaded photovoltaics | 5 | 16,020 | 10,773 |
| Correlated retention | 5 | 14,731 | 8,457 |

Among the 16 dynamics nominations, 11 stopped with evidence of negative gain and four stopped when the original gain test could no longer pass. The remaining dynamics nomination passed in both arms. The savings were 32.75–53.79% by family, and both arms selected the same released policies and recorded zero released raw losses in these dynamics and misdirected assessments. This reduces the cost of declining weak proposals. [Stopping comparison cells](wide_transfer/incumbent-audit-futility-development.csv)
