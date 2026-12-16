# Reuse authenticated monitoring evidence in a fresh fit

Recent ordinary service histories can show that a previously admitted representation no longer explains the decision. This disclosed comparison tests whether carrying those histories into fitting can reduce the repair delay. It leaves an independently sampled pressure challenge and gain audit between the revised candidate and deployment. [Repair procedure](wide_transfer/checked_signal_window_handoff_development.py) · [Earlier recertification experiment](WIDE_TRANSFER_CHECKED_SIGNAL_WINDOWS_DEVELOPMENT.md)

The first handoff requires four consecutive authenticated ordinary pairs with candidate gain below 80% of its archived level. The candidate and reference must both have completed with valid receipts, and the handoff must belong to the withdrawn policy. Those records can rule out spending six further resets on the old policy in fitting. The reference histories can nominate current public landmarks. The learner still checks the sensing command and terminal map on new protected resets. On eight matched beacon draws per law, the handoff occurred only after objective changes. Early gain increased from zero to 11.13%, and median repair fell from 14,914 to 14,088.5 interactions. Final gain stayed at 89.80%. [Return-only records](wide_transfer/window-handoff-development.csv)

A fresh cohort also permits a handoff on the existing structural alarm, after two authenticated histories contradict the checked readout. Use the two most recent reference histories to nominate landmarks when they agree. Any candidate still needs new sensing checks, terminal-map evidence and release audits. [Structural handoff records](wide_transfer/window-handoff-structural-development.csv)

| Beacon edit | Fresh rechecks early gain | Handoff early gain | Median repair with fresh rechecks / handoff | Final handoff gain |
| --- | ---: | ---: | ---: | ---: |
| Dynamics | 45.27% | 69.02% | 13,175.5 / 11,474.5 | 91.29% |
| Objective | 11.13% | 23.01% | 16,204 / 14,414 | 91.29% |
| Observations | 57.15% | 69.02% | 12,201 / 10,820.5 | 91.29% |
| Action meanings | 23.75% | 23.75% | 20,747 / 20,747 | 25.98% |

The handoff preserved all sampled and final beacon gains and every acoustic outcome in these two cohorts. Both adverse conditions ended inactive in both families, and no arm recorded a raw loss, paid loss or scope failure. All 448 records reproduced exactly. The eight-draw comparison leaves the 5% harm target unresolved and action remapping remains a bottleneck. [Per-draw records](wide_transfer/window-handoff-structural-development.csv)

## Apply the handoff to recurring commitments

The same source of authenticated monitoring histories can propose the beginning and end of a repeated sensing interval. On twelve fresh receiver draws per law, it raised early gain from 55.25% to 78.92% after changing dynamics and from 63.17% to 86.75% after recoding observations. Median repair fell from 12,741 to 10,935 interactions and from 12,225 to 10,730. Final gain stayed at 94.59% in every ordinary law. Goal and action changes supplied no handoff in that cohort. [Recurring handoff implementation](wide_transfer/recurring_cadence_handoff_development.py) · [Matched records](wide_transfer/recurring-cadence-handoff-development.csv)

Allowing the inner monitor to hand off on a return alarm still produced zero goal or action transfers on a second twelve-draw cohort. Matched traces showed that the surrounding paired-gain detector issued those withdrawals outside the inner monitor. The repair then started with no cached operating history. [Return-alarm cohort](wide_transfer/recurring-cadence-return-handoff-development.csv)

The next comparison captured histories when the authenticated pairs finished. Fitting could use them only if it started at the same interaction boundary for the same archived controller and the latest two candidate gains were below 80% of the archived gain. This criterion applies when a withdrawal comes from a different monitoring component. New protected sensing and map checks still precede the full independent entry audit. [Boundary handoff implementation](wide_transfer/recurring_cadence_handoff_development.py) · [Boundary cohort](wide_transfer/recurring-cadence-boundary-handoff-development.csv)

| Receiver edit | Fresh recheck early gain | Boundary handoff early gain | Fresh recheck / handoff median repair interactions |
| --- | ---: | ---: | ---: |
| Dynamics | 55.17% | 86.84% | 12,706.5 / 10,900.5 |
| Objective | 23.67% | 63.09% | 13,793.5 / 11,987.5 |
| Observations | 63.09% | 86.75% | 12,190.5 / 10,835 |
| Action meanings | 31.50% | 63.17% | 13,721 / 11,915 |

The boundary handoff kept 94.67% final gain and twelve active final policies in each ordinary law. Both adverse conditions ended inactive and all arms recorded zero raw losses, paid losses and scope failures. The three recurring handoff cohorts contributed 504 independently reproduced records. The near-oracle point gains describe this disclosed receiver. The twelve-draw cohort leaves a pointwise 95% harm upper bound of 22.09% with zero losses. [Boundary cohort](wide_transfer/recurring-cadence-boundary-handoff-development.csv)

## Cost of the unchanged entry audit

The existing audit performs sixteen protected resets in each of three pressure modes. Even when every ordinary return equals the oracle ceiling, four ordinary payouts are needed for the first positive-gain crossing. At the full witnessed episode duration, the 52 required resets cost 6,708 charged interactions in the receiver and 6,604 in the beacon. At the earliest registered assessment, 8,192 interactions after a change, this leaves 1,484 and 1,588 interactions respectively for detection and fitting. Across the four new registered families, the same calculation leaves 1,224–2,420 interactions. The calculation uses the observed full-episode charge and the existing e-process. Shorter admissible episodes can change the charge. [Reproducible audit calculation](wide_transfer/live_admission_clock_cost.py) · [Costs by family](wide_transfer/live-admission-clock-cost.csv)
