# Composed feedback recovered at both late clocks in six disclosed conditions

All 82 jobs passed. Independent verification authenticated 80 source archives covering 10,240 paired draws. All 20 engineering histories, 40 scientific replays, and three hosted report files matched byte for byte. The report SHA-256 is `d10daa27a8e2a01a71ac32f6927b7ba98670936950d784537197504ab2475e41`. [Registration](WIDE_TRANSFER_LIVE_COMPOSED_FEEDBACK.md) · [Hosted report](https://github.com/phierhager/rl-generalization/actions/runs/49154596297/artifacts/16693642570) · [Signed archives](wide_transfer/live-composed-feedback-signed-sources.csv) · [Independent replays](wide_transfer/live-composed-feedback-independent-replays.csv)

| Family and hidden edit | Early control gain | Early composed gain | Final control gain | Final composed gain | Final gain lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ternary interlock, delay | 0% | 55.36% | 0% | 91.51% | 86.97% |
| Binary relay, delay | 49.85% | 58.28% | 83.45% | 87.91% | 82.90% |
| Irreversible ledger, command remap | 0% | 11.30% | 0% | 27.94% | 24.25% |
| Coupled reservoir, objective | 36.17% | 36.17% | 83.01% | 83.01% | 79.29% |

Both the interlock and relay cleared the joint 80% gain and 5% harm target at both late clocks in stationarity, after the blind delay edit, and after an observation edit. No condition cleared joint 90% at both late clocks. The interlock recertified in 491 of 512 delay draws, taking 6,634 charged interactions on average among those recertified. The relay recertified in 490, with a mean of 5,359 compared with 6,403 for the prior portfolio. After the observation edit, the new portfolios had zero early gain in both families and recovered with mean recertification delays of 24,093 in the interlock and 23,492 in the relay. [Condition-level results](wide_transfer/live-composed-feedback-cells.csv)

The ledger's final mean gain was 36.75% in stationarity and 27.94% after its action edit. Paired lower lifts were 33.52 and 24.25 points over the previous portfolio. The reservoir used the same transition branch in both arms and produced matching gain values. Final preservation, ledger improvement, ordinary conditional and unconditional harm, adverse unconditional harm, and zero-spend refusal passed. Final conditional harm upper bounds ranged from 1.97% to 2.65% across the ordinary conditions, and all final unconditional bounds were 1.92%. Both early phase gates and the stationary false-alarm gate failed. The stationary ledger's false-alarm upper bound was 5.22%; the other stationary bounds were 1.92%. [Registered verdict](wide_transfer/live-composed-feedback-verdict.json)

The two named scientific replays per edited condition attributed both delay recoveries in each feedback family and both remapping recoveries in the ledger to an archived transformation that passed fresh admission. All four named observation-edit recoveries in the two delayed feedback families used fresh fitting. These stage counts describe the named replays. [Authenticated replay stages](wide_transfer/live-composed-feedback-replayed-stages.csv)

These draws evaluate live repair in disclosed families. The composed learner and its unchanged thresholds are the subject of a separate hosted seal before selecting new environments.
