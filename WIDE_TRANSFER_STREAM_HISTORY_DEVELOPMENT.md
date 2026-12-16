# Public history features for large readout alphabets

The locked repeated-assignment service declined the compact-history scout in every nominated flexure and reservation draw. The scout checks how many distinct public readings occur across six protected episodes. This disclosed-family diagnostic asks whether a larger alphabet merely defeats the vocabulary limit or whether useful decisions require history features shared across readings. [Verified first assessment](WIDE_TRANSFER_REPEATED_HISTORY_TRANSFER_EXTERNAL_RESULTS.md)

Use protected episodes with the same scouting and repeated-assignment policy for all fits. Compare the existing ten-reading return features with a 128-reading version and a 128-reading version that also tracks elapsed time, dwell before a change, action history, and action-dependent successor changes observed across separate reset folds. The additions use the same feature calculation in each family. Each arm retreats on a reading outside its fitted vocabulary. Fit each representation twice on the same training episodes, once with only terminal returns and once with evaluator-supplied action labels. Score every resulting policy on independent complete episodes. The label fit measures whether the features can express a useful feedback policy at the same data budget.

Use eight fresh draws, 2280200–2280207, for stationary and nominated laws in continuous two-band dispatch, fractional flexure, and irreversible reservations. The nominated laws are observation, dynamics and action meanings, respectively. Reserve draw 2280199 to check mechanics. Use the same 24- and 72-reset fitting allowances and 32 independent assessments per arm. Record fitting and assessment charge, readable alphabet, completed assessments, early retreat, scope failures and normalized oracle gain. Compare the long-budget mean against the wider categorical fit. The development target is at least ten points of added label-fit gain in both large-alphabet nominees and at least five points of added return-fit gain in one. Check a five-point mean preservation margin in load dispatch. These are fixed-law development targets. Live admission, harm, arbitrary-time repair and external transfer require fresh assessments. [Implementation](wide_transfer/stream_history_development.py)

## Results

| 72-reset condition | Compact return fit | Wide return fit | Stream return fit | Wide label fit | Stream label fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Disclosed load dispatch, stationary | 88.72% | 88.72% | 83.33% | 90.91% | 90.80% |
| Disclosed load dispatch, observations | 88.64% | 88.64% | 82.71% | 90.26% | 89.60% |
| Disclosed flexure, stationary | 0.00% | 71.51% | 71.68% | 73.07% | 81.67% |
| Disclosed flexure, dynamics | 0.00% | 75.22% | 73.07% | 78.84% | 84.71% |
| Disclosed reservations, stationary | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Disclosed reservations, action meanings | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

All compact flexure assessments retreated early. The wider fit covered all 96 readings and completed every flexure assessment at 72 resets. The stream features raised the flexure label fits above 80%, with smaller or negative changes in the return fits. The two added-gain criteria and the load preservation criterion failed. In reservations every assessment still retreated early under both 128-reading versions, including the teacher-labeled fits. The follow-up tests whether the reference action can bridge unknown readings without resetting the whole episode. [Reference continuation](WIDE_TRANSFER_REFERENCE_THROUGH_UNKNOWN_DEVELOPMENT.md)

All 576 records passed protection and reproduced byte for byte after the episode-length calculation was tied to the observed full-length command count. The normalized gains and all other fields also matched the initial calculation. The scored CSV SHA-256 was `92056ff2cf98a530c448c2f1f7b0e7a36ff7b6d71496608b7eac62d539a061d6`. The 72 engineering records were separate. [Paired records](wide_transfer/stream-history-development.csv)
