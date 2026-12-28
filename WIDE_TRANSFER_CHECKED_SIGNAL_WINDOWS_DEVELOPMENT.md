# Validate signal memory on disclosed protected simulators

The frozen switching-beacon learner offered zero gain even though its public-information witness reached the ceiling. One candidate explanation is that a full-episode vote pools observations of different latent sources. This disclosed comparison uses the earlier persistent acoustic task and the previously evaluated switching beacon. It tests whether the same protected data can support different memory windows across these mechanisms. [External result](WIDE_TRANSFER_VARIABLE_HISTORY_EXTERNAL_RESULTS.md) · [Controlled memory-window experiment](WIDE_TRANSFER_VALIDATED_MEMORY_WINDOW_DEVELOPMENT.md)

Locate the public commitment request from passive histories and nominate a sensing command using repeated responses on disjoint probe folds. Both arms receive the same 48 protected fitting histories and 32 independent selection histories with uniformly assigned terminal commands. Fit a decision map for each window from the observed outcomes. The adaptive arm chooses the highest-return window from the latest reading, the last seven, fifteen or thirty-one readings, or the whole history. The fixed arm uses the full history. After selection, both face the existing independent command-pair pressure, positive-gain audit and fresh assessment. [Implementation](wide_transfer/checked_signal_windows_development.py)

Across 16 fresh draws per law in each family, both arms earned approval in every ordinary acoustic draw. The adaptive arm reached 93.68%–94.14% gain, and the fixed arm reached 94.14%. In the switching beacon, the adaptive arm approved every ordinary draw and chose a recent window in all 80. Gains increased as follows.

| Switching beacon law | Full history gain | Validated window gain |
| --- | ---: | ---: |
| Stationary | 27.28% | 89.43% |
| Dynamics | 27.28% | 89.43% |
| Objective | 26.44% | 92.12% |
| Observations | 27.28% | 89.43% |
| Action meanings | 29.13% | 91.10% |

The two arms issued no adverse releases in either family. No assessment recorded a raw loss. Sixteen draws give a pointwise 95% harm upper bound of 17.07% at zero observed losses, so the fixed-law pilot leaves the 5% target unverified. All 448 records reproduced exactly. [Fixed-law records](wide_transfer/checked-signal-windows-development.csv)

## Live acquisition and repair

On eight matched live draws per law, the checked-window service recovered final beacon gain of 88.32% after changed dynamics, 66.05% after changed objectives, 89.06% after observation relabeling and 36.37% after action remapping. The whole-history service yielded zero in all four conditions. The first window integration also made repair slower in acoustic localization. For example, after recoding acoustic observations, early gain fell from 81.95% to zero as median repair rose from 11,056 to 24,168 interactions. All 224 records reproduced exactly. [Live implementation](wide_transfer/checked_signal_window_service.py) · [Live records](wide_transfer/checked-signal-window-live-development.csv)

The next comparison retained the established whole-history repair when screening showed less than a five-point advantage for a shorter window and the whole-history rule had positive support. For a previously admitted shorter window, it first rechecked the archived policy on six new protected resets. When that failed, it rechecked the public landmarks and sensing command, then used up to 18 queries to rank permutations of the old commitment map. Candidate selection assumed a 90% probability of the expected positive or negative response. Six further complete returns screened the selected map before the same independent pressure and gain tests. The permutation weights controlled exploration only. [Rebinding implementation](wide_transfer/checked_signal_window_rebinding_service.py)

The rebinding comparison used eight fresh trajectories per arm and law. The table gives average live beacon gain over all draws, including fallback, and median repair latency among completed approvals following a change.

| Law | Window service early / final | Rebinding early / final | Window service / rebinding median interactions |
| --- | ---: | ---: | ---: |
| Stationary | 92.77% / 92.77% | 92.77% / 92.77% | — |
| Dynamics | 0.00% / 77.93% | 34.88% / 92.77% | 25,062.5 / 13,197 |
| Objective | 0.00% / 43.05% | 23.75% / 92.77% | 27,010 / 15,242.5 |
| Observations | 0.00% / 79.41% | 46.76% / 80.90% | 24,874 / 12,178.5 |
| Action meanings | 22.27% / 17.07% | 22.27% / 40.08% | 20,488 / 20,660 |

Acoustic early and late gains matched the original whole-history service in four laws. Action remapping remained a weakness. Acoustic early gain fell from 48.72% to 15.49% and final gain from 86.35% to 82.66%. All changed beacon laws remained below 80% early. Across all live arms there were zero recorded raw or paid losses and zero scope failures. Both adverse laws ended inactive in both families. Zero harm in eight draws gives a pointwise 95% upper bound of 31.23%. These disclosed comparisons leave the early-gain, action-remapping and 5% harm targets unresolved. All 336 rebinding records reproduced exactly. [Rebinding records](wide_transfer/checked-signal-window-rebinding-development.csv)
