# Check which protected decisions supply evidence for repair

Fixed-gap numeric searches spent service time without approving a policy based wholly on post-edit evidence. Two comparisons isolate whether better-chosen action contrasts improve the fit and whether a passive check can locate an edit sooner. All scored draws use previously disclosed freeze–thaw and delta-sigma. [Live search results](WIDE_TRANSFER_PROTECTED_NUMERIC_CHALLENGER_DEVELOPMENT.md)

## Allocate protected actions to decisions

Fit a numeric policy on 48 protected stationary resets. With 16, 32 or 48 further resets under the current law, compare uniform action sampling, mixing 75% incumbent action with 25% uniform sampling, and mixing 75% shared between the archived top two actions with 25% uniform sampling. When the previously admitted representation cannot interpret a current observation, both concentrated designs sample uniformly. All commands retain positive probability. Each method fits cold and, where the current layout matches exactly, archive-anchored proposals. The three-policy bank uses the same independent six-reset screen and 24 independent assessment resets per candidate. [Implementation](wide_transfer/decision_directed_credit_development.py)

For public features \(\phi_t\) and the logged assignment distribution \(p_t\), the action contrast is \(\phi_t\otimes(e_{A_t}-p_t)\). Its conditional covariance is \(\phi_t\phi_t^\top\otimes(\operatorname{diag}p_t-p_tp_t^\top)\). This explicitly accounts for the changed sampling probabilities and separates observed assignment variation from the direction needed to fit the policy. Action propensities and executed commands agreed on all 18,432 protected acquisition resets in an independent replay. The complete comparison reproduced for the first draw of each family and law. [Matched records](wide_transfer/decision-directed-credit-development.csv)

| Disclosed law at 16 fitting resets | Uniform | Incumbent-centered | Top two |
| --- | ---: | ---: | ---: |
| Freeze–thaw stationary | 76.69% | 74.37% | 78.96% |
| Freeze–thaw dynamics | 73.73% | 72.36% | 74.02% |
| Freeze–thaw objective | 55.29% | 40.46% | 50.17% |
| Freeze–thaw observations | 50.86% | 50.86% | 50.86% |
| Delta-sigma stationary | 79.43% | 81.43% | 82.18% |
| Delta-sigma dynamics | 71.59% | 74.36% | 73.69% |
| Delta-sigma objective | 83.32% | 79.62% | 86.06% |
| Delta-sigma observations | 54.75% | 54.75% | 54.75% |

At 48 resets the top-two design raised delta-sigma dynamics from 72.99% to 77.86% and lowered freeze–thaw objective gain from 63.81% to 60.64%. Unconditional concentration on the archived favorite lowered freeze–thaw objective gain at every budget. None of the concentrated designs gave a five-point gain lift over uniform in two conditions. The 1,152 records cover draws 2306190–2306205 and contain no protected raw assessment losses. [All fitting budgets](wide_transfer/decision-directed-credit-development.csv)

## Detect a change in public transitions during existing service

On draws 2306250–2306265, capture the first admitted numeric policy's authenticated ordinary pairs. Fit a one-step forecast of public features on the first eight complete candidate trajectories. Compare ordinal monitors of paired gain, overall prediction error and prediction error projected on the two leading predicted next commands. The last score measures error in the command contrast relative to its predicted margin. The predictor remains fixed. Compare only alarms fully after the edit and before the inherited withdrawal. Existing recoding guards withdrew every first numeric policy before the monitors received a complete post-edit calibration-eligible pair in both observation edits. [Passive implementation](wide_transfer/decision_transition_monitor_development.py)

| Disclosed law | Early paired-gain alarms | Early public-transition alarms | Early decision-projection alarms |
| --- | ---: | ---: | ---: |
| Freeze–thaw dynamics | 3 / 16 | 1 / 16 | 0 / 16 |
| Freeze–thaw objective | 9 / 16 | 0 / 16 | 0 / 16 |
| Delta-sigma dynamics | 5 / 16 | 9 / 16 | 1 / 16 |
| Delta-sigma objective | 5 / 16 | 0 / 16 | 0 / 16 |
| Delta-sigma aliased | 1 / 16 | 5 / 16 | 1 / 16 |
| Delta-sigma misdirected | 1 / 16 | 2 / 16 | 0 / 16 |

Public prediction error added five early dynamics alarms in delta-sigma beyond those with early gain alarms, and four early alarms in its aliased law. It added one early dynamics alarm in freeze–thaw. No monitor alarmed early in aliased freeze–thaw, and only paired gain alarmed early in its misdirected law. The decision projection raised one pre-edit alarm on the same freeze–thaw history shared by all six law assignments. The public and paired-gain monitors raised none before the edit. All three monitors are passive here. On one draw from every family and law, the full underlying operating trace and the monitor records reproduced exactly. The next live comparison tests whether the complementary public alarm helps when it issues an ordinary withdrawal and fresh repair. [Matched monitor records](wide_transfer/decision-transition-monitor-development.csv)

## A public change alarm can withdraw a useful policy

On fresh disclosed draws 2306270–2306285, turn the public forecast alarm into a withdrawal, then use the unchanged repair and admission procedure. In freeze–thaw dynamics the monitor triggered once and recertified, with final mean gain changing from 65.59% to 64.71%. In delta-sigma dynamics it triggered on eight histories, recertified all eight and completed one repair by early assessment. Mean gain fell from 61.40% to 33.76% early and from 64.84% to 57.20% at final assessment. Cumulative gain fell from 58.56% to 47.06%. Neither stationary condition changed. [Live implementation](wide_transfer/live_numeric_transition_response_development.py) · [Matched live outcomes](wide_transfer/live-numeric-transition-response-development.csv)

The same rule produced two earlier withdrawals in delta-sigma's aliased law and five in its misdirected law. Neither arm recorded a raw operating loss in this cohort. All 62 arm traces for the 17 alert histories and the first draw of each condition reproduced exactly. The cumulative loss measures the cost of treating public prediction failure as sufficient to retire an incumbent. The next policy keeps the original withdrawal checks and uses the new signal to request a protected command-pair challenge. A failed challenge supplies direct evidence to withdraw, and any later release requires the same independent entry checks. [Direct pressure review](wide_transfer/live_numeric_transition_pressure_development.py)

## Ask for pressure evidence instead of withdrawing on the forecast alone

On fresh draws 2306300–2306315, test one independent command-pair pressure circuit per alarmed numeric lease. A raw loss on a challenged reset withdraws the active policy. The original operating and pressure checks continue on their own schedule. In delta-sigma dynamics, 13 histories requested 39 protected resets, with no fault veto. Final gain moved from 63.39% to 62.13% and cumulative gain from 59.88% to 58.67%. Freeze–thaw dynamics requested three resets in one history and kept the same final gain. [Selective pressure records](wide_transfer/live-numeric-transition-pressure-development.csv)

The added checks detected two raw faults in aliased delta-sigma and one in its misdirected law. They brought loss-free withdrawal within 4,096 interactions of the edit on 14 rather than 12 of 16 aliased histories and on 16 rather than 15 misdirected histories. The fault checks cost 33, 40 and 42 interactions. No additional check fired in either adverse freeze–thaw law. No operating, paid or scope losses were recorded. All 56 rechecked arm traces reproduced exactly, including every triggered review. The effect spans two laws in one disclosed family. [Matched evidence and timings](wide_transfer/live-numeric-transition-pressure-development.csv)

The separate replay of all eight operating-loss histories from the last held-out study reproduced their original traces. The new forecast failed to trigger a review before every one of those original losses. Some losses occurred within a single complete episode's charge after the edit. The observed alarm benefits therefore motivate testing a complement to scheduled pressure. The next frozen comparison includes a scheduled extra-circuit control to distinguish a useful alarm from a benefit due to added pressure alone. [Incident replays](wide_transfer/live-numeric-transition-pressure-incident-replays.csv) · [Replay procedure](wide_transfer/replay_numeric_transition_pressure_incidents.py) · [Prospective comparison](WIDE_TRANSFER_LIVE_NUMERIC_TRANSITION_PRESSURE_FREEZE.md)

## Reuse unchanged simulation traces

In a deterministic matched replay, the scheduled and triggered services follow the original trajectory until their first extra review. A read-only observer can identify histories with no such review while replaying the original service. Copy its exact trace for those arms. Simulate the rest independently. This changes the evaluation compute cost and preserves every assigned history and measured interaction. Across 30 reserved engineering histories, the shortcut reproduced all 90 traces, avoided 54 of 60 additional simulations, and reduced local elapsed time from 331.52 to 132.63 seconds. The registered run uses its original independent simulations. [Exact replay implementation](wide_transfer/exact_numeric_pressure_replay.py)
