# Staggered pressure transferred, and clock planning missed the gain target

Staggering protected checks improved loss-free withdrawal within 4,096 interactions in two first-assessment families. It passed the registered pressure response, cost and gain preservation gates. The short clock planner transferred in zero of the two required nominated families. The combined study passed nine of thirteen gates. Three ordinary Spades conditions attained at least 80% of oracle improvement with at most 5% harm at both late checkpoints. All three used the inherited complete-program route. No condition met the joint 90% target at both late clocks. [Registration](WIDE_TRANSFER_CLOCK_PRESSURE_TRANSFER_EXTERNAL.md) · [Signed verdict](wide_transfer/clock-pressure-transfer-external-panel-verdict.json)

## Policy gain on nominated edits

Mean final certified gain is reported as a percentage of oracle improvement, with 1,024 matched draws per family and law.

| Family and nominated edit | Full fit with paired pressure | Full fit with staggered pressure | Short stationary fit | Short clock planner |
| --- | ---: | ---: | ---: | ---: |
| Continuous magnetocaloric regenerator, dynamics | 50.02% | 50.03% | 63.13% | 52.37% |
| Stochastic antithetic sampling, observation | 16.03% | 16.64% | 26.55% | 25.44% |
| Native Spades partnership, objective | 92.22% | 92.22% | 92.22% | 92.22% |
| Irreversible sparse factor elimination, actions | 39.13% | 41.23% | 41.23% | 41.23% |

In the regenerator, the clock route was active on 1,015 draws in the nominated condition, and its simultaneous lower lift over the matched stationary fit was −12.77 points at the final clock and −11.00 points cumulatively. In antithetic sampling it was active on 969 draws, with final and cumulative lower lifts of −2.79 and −1.69 points. The preservation gate failed in stationary, dynamics and objective laws of antithetic sampling. The Spades objective edit supplied the only nominated early joint 80% pass. Spades stationary, objective and observation laws supplied the three joint late passes. The final lower bound in the nominated Spades edit was 89.89%, below the registered 90% target. [Cells and confidence bounds](wide_transfer/clock-pressure-transfer-external-cells.csv) · [Active routes and assignment](wide_transfer/clock-pressure-transfer-external-stages.csv)

## Withdrawal, protection and probe cost

The two full-fitting arms used the same nominal intensity. Paired pressure schedules two protected checks about every 6,144 interactions. Staggered pressure schedules one about every 3,072. The paired lower lift is measured in points over the paired schedule. All counts use 1,024 adversarial draws per condition.

| Family and fault | Timely and loss-free, paired | Timely and loss-free, staggered | Paired lower lift |
| --- | ---: | ---: | ---: |
| Antithetic sampling, aliased | 526 | 737 | +11.48 |
| Antithetic sampling, misdirected | 490 | 702 | +11.24 |
| Sparse factor elimination, aliased | 499 | 755 | +14.93 |
| Sparse factor elimination, misdirected | 492 | 720 | +12.14 |

Antithetic sampling gained 248 and 240 timely circuit alarms across those two faults, with fewer timely alarms from other causes. In sparse elimination, timely circuit alarms rose by 485 across both faults and other timely alarms fell by one. The staggered full fit added at most 124.31 mean pressure interactions in any ordinary condition. The two schedules also used different seed indexing for checks within a batch. The follow-up fixes the protected sequence at each probe number to isolate the timing effect. [Alarm and circuit evidence](wide_transfer/clock-pressure-transfer-external-alarm-attribution.csv) · [Follow-up comparison](WIDE_TRANSFER_MATCHED_PRESSURE_PROBES_DEVELOPMENT.md)

Across the four arms, 23 operating loss records occurred in 19 distinct adverse histories. There were no paid losses or scope failures. Ten of the 23 records had at least one completed pressure check that started after the edit and ended before the loss. Among the staggered full fit and short clock arms, the largest conditional upper harm bound was 2.32%, the largest unconditional upper bound was 1.62%, and no positive-exposure condition was underpowered by the registered rule. The final withdrawal, stationary alarm and refusal gates all passed. [All operating-loss timelines](wide_transfer/clock-pressure-transfer-external-incident-timing.csv)

## Verification

The 236 successful original scientific shards and four recovered shards contain exactly 30,720 matched draws. Independent execution reproduced 109 histories byte for byte, including 30 engineering draws, 60 selected scientific edges and all 19 distinct operating-loss histories. The four failed original comparison jobs reproduced the same unused-forecast exception locally. Recovery retained the original registration and regenerated only those missing shards. GitHub throttled a parallel report-only download. The paced build succeeded, and its report matched the independent reconstruction byte for byte. [Original assessment](https://github.com/phierhager/rl-generalization/actions/runs/49660457376) · [Shard recovery](https://github.com/phierhager/rl-generalization/actions/runs/49666207298) · [Authenticated hosted report](https://github.com/phierhager/rl-generalization/actions/runs/49668017529/artifacts/16940358404) · [Archive and replay provenance](wide_transfer/clock-pressure-transfer-external-verification.json)
