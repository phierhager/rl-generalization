# Extend protected pressure checks to controllers with no live circuit

The held-out temporal-memory study recorded 13 operating-loss draws in adverse latent-heat storage. In an exact replay of draw 2234145 in the aliased law, the inherited cached-history controller operated until its first raw loss at interaction 34,465. The registered runtime recorded zero independent circuit checks before that loss. Its monitoring slot contained the current controller and no pressure-probe score. The normal operating mixture subsequently exposed some faults, while no separate command-pair check tested this route. [Verified external report](WIDE_TRANSFER_COHERENT_WINDOW_EXTERNAL_RESULTS.md)

The fallback attaches an uncovered active route to the existing protected command-pair circuit. It retains the same command alphabet, pressure modes, two resets, receipt verification, raw reward floor, and withdrawal behavior. The periodic arm uses the inherited 6,144-interaction threshold. The frequent arm allows a circuit after every 1,024 charged interactions following the start of service or the last completed check. Each check is charged to the same interaction budget. Controllers with inherited pressure checks retain those checks. [Service](wide_transfer/uncovered_route_pressure_service.py)

## Fresh development draws

Compare the earlier learner and periodic circuit on draws 2235400–2235411 across all seven matched laws in the disclosed latent-heat and irreversible rank selection families. The 336 arm records reproduced byte for byte. Neither arm observed an operating loss. The earlier learner left active policies in 28 of 48 adverse draws at the final clock. The periodic circuit left zero and triggered withdrawals in 37 of those draws. Across the ten ordinary cells, mean cumulative gain moved from 40.70% to 39.45% of oracle improvement. [Matched records](wide_transfer/uncovered-route-pressure-development.csv)

On a second matched cohort of ten draws per law, 2235500–2235509, compare the earlier learner, the periodic circuit and the frequent circuit. All 420 arm records reproduced byte for byte. The table reports point estimates. Withdrawal delay is measured from the injected change on draws with a circuit-triggered alarm. Gain uses the full charged clock and gives protected resets zero operating credit. [Matched records](wide_transfer/uncovered-route-pressure-frequent-development.csv)

| Metric | Earlier learner | Periodic circuit | Frequent circuit |
| --- | ---: | ---: | ---: |
| Active at final clock in adverse laws | 21/40 | 0/40 | 0/40 |
| Protection circuit triggered in adverse laws | 0/40 | 34/40 | 36/40 |
| Median delay among circuit alarms |  | 3,131 | 481 |
| Operating losses | 0/140 | 0/140 | 0/140 |
| Pre-edit alarms | 0/140 | 0/140 | 0/140 |
| Mean cumulative gain across ordinary laws | 41.83% | 40.37% | 34.66% |
| Stationary storage cumulative gain | 89.15% | 85.57% | 73.11% |
| Stationary storage final-clock gain | 89.70% | 89.70% | 89.70% |

The 1,024-interaction schedule shortened withdrawal among the draws that fired. Its extra checks consumed service time even when there was no faulty model. The gain difference between the full clock and the final checkpoint exposes that cost. The two adverse cohorts each have at most 12 draws per law and schedule. Zero losses in a ten-draw cell permits a 25.89% pointwise one-sided 95% upper bound. These experiments leave the prospective 5% harm criterion open.

## Replay of the earlier losses

Reconstruct each of the 13 previous losses using the original task draw and experiment namespace. With the periodic circuit, five retained an operating loss and all 13 withdrew. With the frequent circuit, two retained an operating loss and all 13 withdrew. In the two remaining failures the earlier loss occurred 971 or 972 interactions after the edit. The histories were selected for prior failure. This comparison diagnoses the monitoring gap and its timing. [Replayed cases](wide_transfer/uncovered-route-pressure-previous-loss-replays.csv) · [Replay command](wide_transfer/replay_uncovered_pressure_losses.py)

The next prospective learner uses the periodic circuit and retains the independent admission test. It also exercises authenticated operating-evidence handoff for recurring and single-window repair. The frequency decision uses the disclosed comparison above. The external panel will freeze the code before choosing new families and report pressure-triggered withdrawal, ordinary service opportunity costs, and harm separately. [Preselection protocol](WIDE_TRANSFER_PRESSURE_MEMORY_FREEZE.md) · [Risk bounds by monitor schedule](WIDE_TRANSFER_MONITORING_CLOCK_BOUNDS.md)
