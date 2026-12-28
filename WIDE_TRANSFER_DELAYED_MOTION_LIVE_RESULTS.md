# Reusing delayed dynamics accelerated objective repair

The archive-enabled learner met joint 80% gain and 5% harm at both late clocks in eight of twelve ordinary conditions. None reached joint 90%. It passed eight of twelve registered gates. After the shear objective changed, reusing validated structure raised early gain from 0.87% to 23.85% and cut median time to checked recertification from 24,863 to 13,077 interactions. The early objective gate still failed. [Registered protocol](WIDE_TRANSFER_DELAYED_MOTION_LIVE_PROTOCOL.md) · [Verdict](wide_transfer/delayed-motion-live-verdict.json) · [Condition outcomes](wide_transfer/delayed-motion-live-cells.csv)

| Family and law | Early gain | Sampled late gain | Final gain | Final gain lower bound | Conditional harm upper bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shear, stationary | 87.56% | 87.56% | 87.56% | 82.96% | 1.92% |
| Shear, changed dynamics | 88.55% | 88.55% | 88.55% | 83.93% | 1.92% |
| Shear, changed objective | 23.85% | 85.71% | 85.66% | 80.72% | 1.92% |
| Shear, remapped commands | 0.00% | 87.20% | 87.20% | 82.59% | 1.92% |
| Shear, observation recoding | 0.00% | 24.19% | 24.19% | 20.93% | 1.92% |
| Radiative emitter, stationary | 93.36% | 93.36% | 93.36% | 88.69% | 1.92% |
| Radiative emitter, changed dynamics | 93.68% | 93.68% | 93.68% | 89.01% | 1.92% |
| Radiative emitter, changed objective | 46.91% | 93.32% | 93.32% | 88.63% | 1.92% |
| Radiative emitter, remapped commands | 0.00% | 93.51% | 93.51% | 88.85% | 1.92% |
| Radiative emitter, observation recoding | 0.02% | 13.72% | 13.72% | 10.55% | 1.92% |
| Censored competing events, observation recoding | 0.11% | 0.11% | 0.09% | −2.63% | 32.71% |
| Masked strip packing, remapped commands | 0.00% | 0.00% | 0.00% | −2.71% | Unresolved |

## Which repairs transferred

The shear objective edit produced 490 checked motion repairs. The first repair reused archived structure in 287 draws, with 132 of those repairs complete at the early clock. Compared with the cold delayed arm, the paired early lower lift was 16.51 points and the cumulative lower lift was 15.29 points. In the emitter objective law, the first repair reused archived structure in 499 of 505 repaired draws. This moved the median delay from 24,998 to 12,143 interactions, early gain from 0.18% to 46.91%, and cumulative gain from 20.98% to 55.54%. The 255 early emitter repairs fell short of the availability needed for joint 80%. [Condition outcomes](wide_transfer/delayed-motion-live-cells.csv) · [Trial stages](wide_transfer/delayed-motion-live-stages.csv) · [Early timing analysis](EARLY_CERTIFICATE_HEADROOM.md)

The 287 retained shear repairs each spent 2,660 interactions on fitting and the pressure precheck. The entry audit used at least 6,916. That minimum total of 9,576 interactions exceeds the 8,797-interaction timing requirement for 90% probability of clearing the early gain gate even with a 95% fresh gain ceiling and no delay before the repair begins. The median time from the edit to starting these repairs was another 2,513 interactions. [Trial stages](wide_transfer/delayed-motion-live-stages.csv) · [Early timing analysis](EARLY_CERTIFICATE_HEADROOM.md)

All checked action-remapping repairs used a fresh fit. The shear and emitter action laws obtained 512 and 509 fresh checked repairs with medians of 22,874 and 23,032 interactions. None arrived at the early clock. The dynamics edits retained their earlier certified controllers, with no motion alarms or new motion repairs. Observation recoding produced zero fresh checked motion approvals for either family. Other proposal routes supplied the limited late gains under recoding. [Verified trial stages](wide_transfer/delayed-motion-live-stages.csv)

## Safety and failed gates

| Failed gate | Verified outcome |
| --- | --- |
| Early joint 80% | Shear dynamics passed. The shear objective gain lower bound was 16.84%. |
| Dynamics lift | The shear final gain lower lift was 3.74 points against checked completion and 6.89 against the one-step pulse learner. Five points were required against each. |
| Ordinary preservation | The shear and emitter observation cumulative lower lifts versus checked completion were −6.78 and −10.71 points. The emitter final lower lift was −5.34 points. The floor was −5 points. |
| Measured harm | Competing-event observations exposed 25 draws, with zero observed losses and a 32.71% conditional upper bound. Strip packing had no exposure. |

All four adverse conditions met the final activity upper limit. Both adverse shear laws had zero final active trials. Both adverse emitter laws had two active trials, with activity upper bounds of 2.84%. The primary arm had one raw loss under the aliased emitter law and none in the other conditions. In that cell, the conditional and unconditional raw harm upper bounds were 2.45% and 2.42%. There were zero paid losses or scope failures, and both unprotected controls refused every draw before spending. [Condition outcomes](wide_transfer/delayed-motion-live-cells.csv)

## Authentication

All 74 jobs succeeded at assessment commit `79a03d9a3d5ad11942846bdb70d2bba26342b6b6`. The lock SHA-256 is `e03e20686f8202a0fc9b1013775de2cb46654ecda73c0d5fa97f649e45d1f111`. The 72 authenticated scientific shards cover 9,216 paired four-arm histories. The independent assembly matched all three hosted report members byte for byte. The report ZIP SHA-256 is `4dcd6a204d335697b8ab2d3ad014ee4e477fa1e7956ca2988178b27c4193d363`. [Hosted workflow](https://github.com/phierhager/rl-generalization/actions/runs/49446484487) · [Hosted report](https://github.com/phierhager/rl-generalization/actions/runs/49446484487/artifacts/16837702845) · [Signed sources](wide_transfer/delayed-motion-live-signed-sources.csv) · [Verification](wide_transfer/delayed-motion-live-verification.json)

Independent replay covered 18 engineering histories, 36 sampled scientific histories and all 25 distinct operating-loss histories. Seventy-one matched byte for byte. The other eight differed by at most 4.44 × 10⁻¹⁶ in a numeric witness diagnostic. Their gains, releases, alarms and losses reproduced exactly. [Replay roster](wide_transfer/delayed-motion-live-independent-replays.csv)
