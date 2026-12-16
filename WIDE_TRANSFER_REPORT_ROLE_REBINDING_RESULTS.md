# Coordinated rebinding recovered the exchanged producer and lost ground after dynamics changes

All 94 jobs passed. Independent verification matched 92 source archives covering 11,776 paired draws, 23 engineering histories, 46 scientific replays, and all three hosted report files. The report SHA-256 is `36846ec5ad5415f3e6567b2ed7f6fd76659133cf526577122c646f745f3e3f10`. [Registration](WIDE_TRANSFER_REPORT_ROLE_REBINDING.md) · [Hosted report](https://github.com/phierhager/rl-generalization/actions/runs/49185834642/artifacts/16707585048) · [Signed sources](wide_transfer/report-role-rebinding-signed-sources.csv) · [Independent replays](wide_transfer/report-role-rebinding-independent-replays.csv)

## Buffered telemetry after a blind command exchange

| Outcome | Archived response repair | Coordinated producer repair |
| --- | ---: | ---: |
| Initial certificates | 508 / 512 | 508 / 512 |
| Early oracle-relative gain | 0.00% | 18.57% |
| Sampled late gain | 55.63% | 86.23% |
| Final gain | 56.34% | 86.54% |
| Final gain lower bound | 48.20% | 81.75% |
| Recertifications | 318 / 512 | 487 / 512 |
| Mean recertification delay among successes | 28,161 | 13,517 |
| Mean clipped delay across all draws | 29,906 | 14,457 |
| Early conditional harm upper bound | 8.12% | 4.44% |
| Final conditional harm upper bound | 3.16% | 2.09% |

The coordinated arm started a producer screen on 506 draws and independently admitted a producer replacement on 473. The additional screen charged an average of 538 interactions across all 512 draws. The lower bound on interactions saved before recertification was 14,201. The simultaneous paired lower gains were 12.64 points early and 22.25 points at the sampled late clock. The sampled and final gain lower bounds both passed 80%. Early gain reached 18.57%, far below the near-oracle target. [Verified cells](wide_transfer/report-role-rebinding-cells.csv)

## Preservation failure

The study passed nine of ten registered gates. Ordinary telemetry dynamics missed preservation at both late clocks. Sampled gain fell from 60.96% to 52.84%, and final gain fell from 61.26% to 53.61%. The corresponding paired lower differences were −13.21 and −12.61 oracle points against the −5 point margin. Recertifications fell from 403 to 353. The extra screen ran on 260 dynamics draws and produced zero replacements. Both matched adverse telemetry laws showed the same loss of 50 recertifications. These results motivate checking whether a failed return screen also contains evidence that the old command stopped producing the report before spending on a coordinated repair. [Registered decision](wide_transfer/report-role-rebinding-verdict.json) · [Verified cells](wide_transfer/report-role-rebinding-cells.csv)

The ordinary conditional and absolute harm, stationary alarm, and refusal gates all passed. The final unconditional harm upper bound was 1.92% in every qualified cell. The circular phase conditions had identical checkpoint gains in both arms, and the diagnosis controls cleared the preservation margin. This development comparison used fresh draws from disclosed families. It measures when repairing linked command meanings can help and when spending on the same repair can delay recovery. [Source receipts](wide_transfer/report-role-rebinding-source-receipts.csv)
