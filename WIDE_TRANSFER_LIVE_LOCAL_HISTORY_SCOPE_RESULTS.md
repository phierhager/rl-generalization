# Local reference improves gain when a wider controller can resume

The registered comparison passed seven of thirteen gates on 11,520 fresh matched histories from four disclosed families. Local reference decisions increased final photon-counter gain after a dynamics change from 47.22% of oracle improvement with the existing portfolio and 58.03% with a wider controller that retreated to 79.79%. The simultaneous lower bound was 73.60%, short of the 80% target. After Dark Hex command remapping, gain reached 1.09%. [Protocol](WIDE_TRANSFER_LIVE_LOCAL_HISTORY_SCOPE.md) · [Authenticated report](https://github.com/phierhager/rl-generalization/actions/runs/49976991308/artifacts/17083370203)

## Gain, admission and repair

| Prespecified condition | Original final gain | Wider retreat | Local reference | Local lower bound | Wider approvals in local arm | Fresh local approvals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Counterflow observations | 49.34% | 49.64% | 49.00% | 41.77% | 21/384 | 21 |
| Sorbent objective | 87.21% | 87.21% | 87.21% | 80.59% | 0/384 | 0 |
| Dark Hex commands | 0% | 0% | 1.09% | −2.84% | 149/384 | 21 |
| Photon-counter dynamics | 47.22% | 58.03% | 79.79% | 73.60% | 384/384 | 0 |

The approval columns count the wider offers admitted in the local-reference arm. The sorbent portfolio used its structured controllers in that condition. In the photon-counter dynamics change, the simultaneous paired lower lift at the two late clocks was 27.57 points over the original at both clocks and 15.87 and 15.65 points over wider retreat. All 384 local policies carried through with a verified post-edit renewal. The photon-counter observation change reached 75.79% at both late clocks with 384 fresh local approvals. The command change reached 73.69% at the final clock with 274 fresh local approvals. [Registered cells](wide_transfer/live-local-history-scope-cells.csv) · [Admission freshness](wide_transfer/live-local-history-scope-nominated-admission-freshness.csv)

Dark Hex recorded 149 wider approvals from attempts started before command remapping and 21 fresh approvals. Forty wider policies remained active at the final clock, including 17 carried with a check, two whose approvals crossed the edit and 21 freshly approved policies. Under the stationary law, local reference reached 10.82% final gain with a 6.42% simultaneous lower bound. Under the native dynamics law it reached 12.01% with a 7.53% lower bound. The large command-remapping gap persists after some controllers clear the gain audit. [Wider offer and admission counts](wide_transfer/live-local-history-scope-wider-trial-stages.csv)

Only the three sorbent conditions for stationary, dynamics and objective laws met the joint 80% gain and 5% harm target at both late clocks. None of the four nominated changes reached it at the early clock. The corresponding 90% counts were zero. The registered transfer and preservation gates passed, including structured-route preservation in counterflow and sorbent packing. Both panel-level 80% gates, photon joint 80%, native lift, harm and exposure precision failed. [Registered verdict](wide_transfer/live-local-history-scope-verdict.json)

## Safety and verification

One local-reference history incurred an operating loss in the photon-counter misdirected law. Neither control incurred an operating loss. The maximum unconditional harm upper bound was 3.21%. In the two exposure-limited Dark Hex laws, 149 command-remap and 147 observation-recode histories exposed the policy with zero observed operating losses, giving conditional harm upper bounds of 6.43% and 6.52%. With 384 draws and this simultaneous error allowance, the 5% conditional target requires at least 194 zero-loss exposures. All three arms recorded zero assessment losses, paid losses and scope failures. Adverse withdrawal, stationary alarms and refusal passed. All 2,304 arm histories in the inadequate-scope conditions ended in refusal without spending an interaction. [Signed cells](wide_transfer/live-local-history-scope-cells.csv)

The instrumented loss replay reproduced the signed history exactly. The triggering command was issued on a familiar reading 20 interactions after the previous unfamiliar decision in the same episode. The raw loss became visible seven interactions after the trigger. The operating protection kept the paid return at the reference floor. This incident motivates a prospective adverse case with changed consequences after a familiar reading returns. [Loss replay](wide_transfer/live-local-history-scope-loss-commitment.json)

All 242 GitHub Actions jobs succeeded. All 240 scientific archives authenticated and reassembled the hosted report byte for byte. The 30 reserved histories, 60 shard boundaries, 30 final draw identities and the one loss history reproduced exactly. [Workflow](https://github.com/phierhager/rl-generalization/actions/runs/49976991308) · [Archive receipts](wide_transfer/live-local-history-scope-signed-source-receipts.csv) · [Independent histories](wide_transfer/live-local-history-scope-independent-replays.csv) · [Verification](wide_transfer/live-local-history-scope-verification.json)

## Diagnose the effect of the guard on fixed released policies

Select the first final local-reference release in each ordinary condition and shard. This gives 87 controllers across 11 conditions. Reproduce their original assessment paths. On fresh paired protected resets, fix the policy weights and switch only the guard between local reference and whole-episode retreat. All 1,392 pairs followed the same path before the first unfamiliar reading, and neither guard recorded an assessment loss on these resets. All 87 comparison records reproduced byte for byte. The sample describes admitted policies. The registered service metrics include all histories and the effects of selection, operating allocation and repair.

| Selected final controllers | Controllers | Fresh local gain | Fresh episode-retreat gain | Episodes that resumed after an unfamiliar reading in the signed assessments |
| --- | ---: | ---: | ---: | ---: |
| Photon-counter dynamics | 8 | 85.94% | 67.25% | 26/128 |
| Photon-counter observations | 8 | 76.43% | 48.34% | 53/128 |
| Dark Hex commands | 8 | 12.10% | 0% | 128/128 |
| Dark Hex dynamics | 8 | 22.95% | 0.77% | 128/128 |

In the photon-counter dynamics sample, 115 of 128 signed assessment paths required contradictory commands for a repeated public-reading and previous-command pair. In the original repeated scout this gives those complete paths zero propensity. These paths contributed 73.12 of the 81.55 oracle gain points in the selected assessments. In Dark Hex command remapping, 16 of 128 paths had that property and contributed 0.44 of 11.49 points. Resuming after an unfamiliar reading recovered useful continuation in both cases. The larger live gain also required an effective fitted controller and enough successful revalidation to keep it available. [Fixed-controller assessments](wide_transfer/live-local-history-scope-path-attribution.csv) · [Diagnostic](wide_transfer/live_local_history_scope_path_attribution.py)
