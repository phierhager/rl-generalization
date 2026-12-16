# Withdraw when a completed reply frame disappears

Completed observation windows transferred in phase inspection and irreversible bridge trimming. The held-out study missed every nominated early gate. The archive shortened fitting, and the first alarm still arrived after a median of about 2,300 interactions in both nominated laws. [Held-out evidence](WIDE_TRANSFER_COMPLETED_WINDOW_TRANSFER_EXTERNAL_RESULTS.md)

We recomputed the expected early gain of the same certified repairs after moving their release times. The calculation averages over all 512 signed histories in each nominated law and the full registered uniform early-checkpoint distribution. Histories without a retained repair contribute zero. It holds the eventual policy, audit and gain fixed. [Reproduction](wide_transfer/completed_window_interaction_budget.py) · [Derived timings](wide_transfer/completed-window-interaction-budget.csv)

| Nominated condition | Recorded timing | Fit starts at edit | Fitting charge removed | Audit charge only |
| --- | ---: | ---: | ---: | ---: |
| Phase inspection, observation edit | 50.72% | 76.54% | 76.86% | 88.78% |
| Bridge trimming, action edit | 45.77% | 66.85% | 80.48% | 88.03% |

Use already paid ordinary monitored pairs to check for the two public landmarks that delimit a complete frame. Withdraw through the existing repair process when an entire verified episode lacks an ordered pair of these landmarks. Structural alarms require a complete ordinary episode and authenticated paired receipts. The check runs only for active completed-window controllers. The existing return and pressure alarms remain available during operation. [Monitor](wide_transfer/completed_window_monitor_development.py)

On 16 fresh draws per law, the check raised early gain after observation recoding from 38.54% to 61.46% in phase inspection, from 41.56% to 65.31% in bridge trimming, and from 70.50% to 94.24% in censored service. Median alarm times fell from roughly 2,400 interactions to 232–286 interactions. The later action, dynamics and objective edits retain the same frame landmarks and did not activate this check.

After a frame alarm, a second arm uses two fresh fallback episodes to infer new landmarks, checks one omitted query for completed silence, and screens three protected returns with the archived timing table in the new frame. It proposes the archived assignment only when these checks support it and the existing audit still fits the remaining allowance. The ordinary independent gain and pressure audit controls deployment. [Archive repair](wide_transfer/completed_window_marker_repair.py)

| Observation edit | Early gain with previous service | With frame check | With frame check and archive reassignment | Final gain with reassignment | Median repair with reassignment |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase inspection | 27.99% | 66.28% | 83.90% | 89.57% | 8,784.5 |
| Bridge trimming | 29.58% | 70.19% | 84.06% | 89.99% | 8,237.5 |
| Censored service | 76.58% | 88.25% | 94.15% | 94.15% | 7,920.5 |

The reassignment produced checked proposals on all 16 fresh observation-edit draws in each family. Both comparisons recorded zero raw losses, paid losses and scope failures. Final active counts in both adverse laws were zero. The samples come from disclosed families and quantify development effects. Confirmatory gain and conditional harm bounds require new held-out families and larger exposure counts.

Run the frame comparison on draws 2260200–2260215 and the reassignment on draws 2260300–2260315. Independent executions reproduced all 672 and 1,008 CSV rows byte for byte. The respective SHA-256 digests are `f32abc991dfd0014ba64f108c149d51584acfd1636958e2d1527faf145959fdd` and `a1151026269f445c4a58c7e4a566a9774f3d55677a93ec5829c5c4027e10b26c`.

```bash
python -m wide_transfer.completed_window_monitor_development --first-draw 2260200 --output /tmp/completed-window-frame-check.csv
python -m wide_transfer.completed_window_marker_repair --first-draw 2260300 --output /tmp/completed-window-marker-repair.csv
```
