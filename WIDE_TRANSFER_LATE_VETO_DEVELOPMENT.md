# Can protected interventions identify which late response to withhold?

The adaptive-audit panel's available misdirected challenge raised pressure on an early fault. A separate replay found that the failure of interest followed a second response, including responses covered by exact-time permissions. On a disjoint sample of disclosed repairs, test whether the learner can locate that failure and confirm a narrower policy using bounded protected experience. [Earlier second-response comparison](WIDE_TRANSFER_SECOND_RESPONSE_SCOPE_DEVELOPMENT.md)

Use 96 independent protected executions of the approved repair to nominate the time with the most raw losses following its second response. Require at least three such outcomes at the nominated time. The alternative scope keeps the first response and withdraws at the nominated second-response time. Use fresh matched pairs to test whether withdrawal reduces harm. Retain the veto only if the one-sided paired sign test clears 5% after 96 pairs. Compare the challenge actually available in the misdirected law with an evaluator intervention that also raises repair pressure. The veto fitter sees public times, decisions, and outcomes. Only the simulator selects the pressure. Evaluate the two decisions and the original scope on independent forced resets. [Fitting and validation](wide_transfer/late_veto_learning_development.py)

| Mechanism | Validated vetoes with available / aligned pressure | Forced repair losses before / after aligned veto | Ordinary dynamics oracle gain loss |
| --- | ---: | ---: | ---: |
| Crazyhouse | 0 / 13 of 15 | 59 / 5 | 3.43 pp |
| Hydrodynamic lubrication | 0 / 13 of 13 | 46 / 0 | 3.30 pp |
| Stochastic resighting | 0 / 7 of 9 | 25 / 3 | 2.19 pp |

The available challenge produced 17 fitting losses and zero losses following the second response. The evaluator's aligned pressure produced 345 fitting losses after the second response. The confirmation comparisons recorded 308 avoided losses and zero induced losses. All 33 accepted vetoes identified the command with five decisions remaining, the shared time boundary used by these three adapters. The aligned comparison spent about 4,100–4,300 interactions fitting and 8,200–8,650 more where paired confirmation ran. This isolates targeted fault discovery and protected intervention as separate requirements for a decision-level repair. The 222 policy assessments reproduced byte for byte. [Verified matched cells](wide_transfer/allocated-repair-learned-veto-development.csv)

## Stop collecting once the evidence supports a decision

On a different disclosed cohort of 39 approved repairs, use the same aligned simulator pressure to compare the fixed schedule with stopping nomination at the third observed late harm at a given time. An additional arm stops independent confirmation using a mixture of likelihood ratios for the signs of discordant pairs. With no benefit from the veto, the probability of an avoided harm at each discordant pair is at most one half. Each ratio therefore has conditional mean at most one. Stop for approval when the mixture crosses 20, or for futility when all remaining pairs favoring the veto would still leave it below 20. Charge each arm through the pair on which it would stop. [Stopped evidence comparison](wide_transfer/late_veto_stopping_development.py)

All three schedules approved exactly the same 31 repairs, with the same independent returns and losses. Early nomination and stopped confirmation cut mean interactions by 49.78% in Crazyhouse, 47.22% in lubrication, and 50.92% in resighting. The independent forced repair assessments recorded one, six, and seven losses in those families, respectively. All 234 policy assessments matched an exact replay. This measures the experience saved after a relevant probe is available. [Verified stopping comparisons](wide_transfer/allocated-repair-stopped-veto-development.csv)

## Choose among protected probe modes

On 31 different disclosed approved repairs, offer three unlabeled reset modes. Both menus include ordinary resets and the originally advertised challenge. In one menu the third mode exposes the pressure that makes the later response fail. In the other it changes pressure only in the original channel. Match reset randomness for corresponding modes across menus. Compare the advertised mode alone, balanced mode visits, and adaptive allocation by either overall raw losses or raw losses on paths with a later response. Each allocation gets 96 fitting resets. A timing veto needs at least three fitting losses at the same time and independent paired confirmation. Policies are assessed under ordinary and forced pressure after the gate. [Probe mode selection](wide_transfer/late_veto_probe_selection_development.py)

| Protected modes | Allocation | Validated vetoes | Forced later-response losses |
| --- | --- | ---: | ---: |
| Includes relevant pressure | Advertised challenge | 0 / 31 | 96 |
| Includes relevant pressure | Balanced visits | 13 / 31 | 55 |
| Includes relevant pressure | Adaptive, all raw losses | 22 / 31 | 12 |
| Includes relevant pressure | Adaptive, losses after the later response | 22 / 31 | 12 |
| Lacks relevant pressure | All four allocations | 0 / 31 each | 96 each |

Adaptive allocation discovered more independently confirmed repairs when the menu exposed the relevant pressure. The two adaptive loss scores selected the same 22 vetoes on these draws. The targeted rule's ordinary dynamics gain cost ranged from 1.11 to 3.22 oracle percentage points across the families. These probes were evaluator-defined intervention modes. The learner selected between them from observed protected outcomes. [Matched draws](wide_transfer/late-veto-probe-selection-dev-draws.csv) · [Cells](wide_transfer/late-veto-probe-selection-dev-cells.csv)
