# Sequential ranks detect large declines with limited protected experience

For a fixed policy and reference, let each complete authenticated ordinary reset pair supply one signed return difference. Under independent stationary pairs, add an independent random tie break and rank each difference among the observations seen so far. The insertion rank at observation `t` is uniform on `1` through `t`, independently of previous insertion ranks. This follows from the bijection between orderings of `t` distinct paired observations and sequences of their successive insertion ranks.

For each rank, average the three factors proportional to `(t - rank + 1)^k` for `k` equal to 1, 4 and 12. Normalize each factor by its mean over the uniform rank law. The factor then has conditional expectation one given the past ranks. A mixture over candidate change times with weights `1/(s(s+1))` yields an anytime test for that stationary protected outcome law. The guarantee applies within a fixed lease and when complete pairs are enrolled without selecting them by their realized returns. The test can respond to distribution changes even at constant mean. [Rank procedure and exact rank fixture](wide_transfer/ordinal_gain_change_development.py) · [Restarting evidence mixture](wide_transfer/offline_restart_probe_monitor.py)

The matched simulations use 96 paired outcomes, 4,096 histories per condition, a 1% nominal alarm threshold, and declines beginning after 6, 16, 32 or 64 observations. The inherited comparator uses 16 initial calibration pairs and six current pairs per block. The finite-horizon comparator spends its full error allocation across the blocks that fit in 96 observations. [All exact simulation records](wide_transfer/ordinal-gain-change-development.csv)

| Retrospective condition | Inherited rank blocks | Finite-horizon rank blocks | Sequential ranks |
| --- | ---: | ---: | ---: |
| Continuous drop of .22 after 6 pairs, detection within 16 pairs | 0% | 0.02% | 41.82% |
| Continuous drop of .10 after 32 pairs, detection within 16 pairs | 0.29% | 2.91% | 26.17% |
| Continuous drop of .22 after 32 pairs, detection within 16 pairs | 47.83% | 88.60% | 99.46% |
| Binary drop of .22 after 32 pairs, detection within 16 pairs | 0.02% | 0.12% | 0.39% |
| Stationary continuous alarms | 0% | 0% | 0.56% |
| Stationary binary alarms | 0% | 0.02% | 0.54% |

Sequential ranks avoid fixing a calibration boundary that an early change can contaminate. Binary outcomes often supply too little ordered evidence within the budget. After a variance-only edit at pair six, sequential ranks triggered within 16 pairs in 38 of 4,096 histories even though the mean stayed fixed. The simulations measure alarms and delays. They do not certify a deployable policy or bound operating harm. All 66 records reproduced byte for byte with SHA-256 `54b33eff7ec7140757d7e5dda743daf7f5e0d7b4511f858d23f6bc6c15a928f8`.

## Replay authenticated numeric leases

Replay the first numeric lease admitted before the edit in seven disclosed family-law cells. Monitor at most 288 complete ordinary pairs from that lease and stop observing at its original withdrawal. The source policy and the measured interaction clocks remain fixed. Across 56 histories, the recorded live monitor withdrew on all eight fermenter recodings. Sequential ranks provided an in-window alarm before or at that withdrawal in four, issued one earlier alarm before the edit, and had insufficient evidence by the original withdrawal in three. One of 24 stationary histories also raised a sequential rank alarm. [Matched replay](wide_transfer/ordinal-live-numeric-renewal-replay.csv)

In buoyancy, the average paired return of the admitted policy declined from 43.99% to 41.05% of the oracle envelope, with medians of 60 pre-edit and 125.5 post-edit pairs. Sequential ranks detected one of eight buoyancy objective changes and one of eight conveyor dynamics changes in the early window. The inherited monitor detected neither. The original policy can stay materially better than retreat while a different policy would recover more of the new objective. The evidence favors testing viable alternatives when the observed return of the incumbent moves too little to justify withdrawal. All 168 records reproduced byte for byte with SHA-256 `45a67430fd0282a31893317d579d4750851f1e87584f2bba40b59983273dbd96`. [Replay procedure](wide_transfer/ordinal_live_numeric_renewal_replay.py)
