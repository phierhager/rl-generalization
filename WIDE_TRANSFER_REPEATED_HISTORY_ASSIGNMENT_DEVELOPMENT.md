# Test repeated action assignments for terminal credit

The first live return fit made useful forecasting candidates, and its history arm averaged 57.31%–71.58% of oracle gain at the final clock. Four of the five ordinary forecasting laws exceeded 80% on histories whose candidate was active. The next comparison asks whether protected fitting can make strong proposals more often using the same interaction allowance. [Live return fit](WIDE_TRANSFER_HISTORY_RETURN_LIVE_DEVELOPMENT.md)

Compare assigning a fresh uniform command at each visit with drawing one uniform command for each pair of current and previous public readings within an episode. Clear the assignment table at every reset. For action-independent reading histories, a key with \(n\) visits contributes expected squared centered command count proportional to \(n\) under independent assignments and \(n^2\) under repeated assignments. This increases the variation seen in aggregate returns for frequently repeated keys. The result depends on how credit aligns with the repeated keys and how commands affect later visits. The complete-policy screen, entry evidence and circuit checks keep their independent samples and requirements.

Use engineering draw 2276399 and fixed-law draws 2276400–2276407 across the four disclosed families and five ordinary laws. Give both arms 24 protected fitting episodes and the same 32 separate assessment resets. Measure the normalized squared centered assignment counts and paired proposal gain. A five-point mean gain lift in at least three forecasting laws would justify retaining repeated assignments as a live candidate. Numeric gains and charges in every law remain part of the assessment.

In the live comparison, use the same first six independent scout episodes in both arms. If the compact support check passes, the treatment applies repeated assignments to the remaining 18 fitting episodes. Assessment draws 2276500–2276515 cover all five ordinary laws, both adverse laws and both refusal conditions on the same disclosed roster. Require both late point gains at 80% in at least two forecasting laws and a ten-point final lift over independent assignments in at least two. Report all raw losses and final adverse assignments, require zero paid losses and scope failures, and check zero-spend refusal and gain preservation outside forecasting. The two comparisons test assignment precision and live service under the existing exploration scope. [Implementation](wide_transfer/repeated_history_assignment_development.py)

## Fixed-law results

Repeating the assignment exceeded the five-point lift requirement in four of the five forecasting laws at the same 24-reset fitting budget. It increased the measured squared centered action counts by 18.46–21.96 times in forecasting. Each cell used eight matched draws. [Fixed-law assessments](wide_transfer/repeated-history-assignment-development.csv)

| Forecasting law | Independent-assignment gain | Repeated-assignment gain | Lift |
| --- | ---: | ---: | ---: |
| Stationary | 84.83% | 90.22% | +5.39 points |
| Dynamics | 89.81% | 95.40% | +5.59 points |
| Objective | 83.87% | 91.26% | +7.38 points |
| Observation | 88.40% | 92.05% | +3.65 points |
| Action meanings | 82.11% | 89.96% | +7.84 points |

The guard withdrew on unseen readings in the two large-prefix families, where both assignments ended with zero gain despite large changes in squared counts. The nonlinear kinetics gain stayed below 5% after guarded withdrawals. Increased assignment variation helps when the resulting queries expose credit in reusable public contexts. All 320 assessments finished with zero scope failures and reproduced byte for byte in an independent run. The CSV SHA-256 was `18a15d5f18e54a2b1cfba139d8199ab7e0db3153c7343cd58b23e83c6b8f3d95`. The live comparison evaluates the version with the initial independent scout and its unchanged complete-policy protections.

## Live results

The repeated-assignment arm reached both late 80% point targets in four forecasting laws, above the required two. It improved final gain by at least ten points in all five. All 16 repeated-assignment policies in each ordinary forecasting law were active at the final checkpoint. In the observation edit, the active count rose from eight to 16 and mean gain among active histories rose from 84.12% to 86.23%. This contrast locates most of that edit's gain in availability and recertification. [Live records](wide_transfer/repeated-history-assignment-live-development.csv)

| Forecasting law | Independent final gain | Repeated early gain | Repeated sampled gain | Repeated final gain | Final lift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stationary | 71.46% | 85.56% | 85.56% | 85.56% | +14.10 points |
| Dynamics | 70.94% | 82.87% | 78.29% | 83.90% | +12.96 points |
| Objective | 70.78% | 85.23% | 85.23% | 85.23% | +14.45 points |
| Observation | 42.06% | 32.22% | 86.23% | 86.23% | +44.17 points |
| Action meanings | 51.23% | 26.92% | 84.79% | 84.79% | +33.55 points |

The early action-meaning gain fell from 36.41% to 26.92%. The median time to a new approval after the observation edit was 13,677 interactions in 16 repeated-assignment histories and 13,580 in the eight repaired independent-assignment histories. The repeated arm recorded no ordinary gain drop above five points in the other disclosed families at any measured phase. Both arms had zero final adverse assignments and zero observed raw losses, paid losses and scope failures. All 64 refusal rows spent zero interactions. Independent execution reproduced all 960 records byte for byte. These are development estimates from 16 draws per law. The first external study fixes the learner and gates before selecting new families. [Replay receipt](wide_transfer/repeated-history-assignment-live-verification.json) · [External freeze](WIDE_TRANSFER_REPEATED_HISTORY_TRANSFER_FREEZE.md)
