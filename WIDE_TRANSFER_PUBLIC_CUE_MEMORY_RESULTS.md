# Retaining transient public cues improved fixed-law decisions

Six of seven registered gates passed. Across convention teaching and competing renewal races, retaining cue identity reached joint 80% oracle gain and 5% harm in all ten ordinary conditions and joint 90% in six. Each ordinary condition had 512 releases with zero observed assessment harms. The overall harm gate failed on the adverse renewal laws because four releases per law left conditional harm unresolved. [Protocol](WIDE_TRANSFER_PUBLIC_CUE_MEMORY.md) · [GitHub Actions](https://github.com/phierhager/rl-generalization/actions/runs/49234712404)

## Fixed-law gain and controls

Offered gain below is the percentage of oracle improvement across all draws, including retreat. The last two columns give the retained policy's simultaneous gain lower bound and its paired lower bound over a policy that can sustain commands but responds identically to either of the nominated cues. [Full cells](wide_transfer/public-cue-memory-cells.csv)

| Family | Law | Categorical graph | Current cue | Constant after cue | Retained cue | Retained lower bound | Lift over constant lower bound |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Teaching | Stationary | 0.00 | 0.00 | 46.85 | 94.05 | 90.21 | 44.15 |
| Teaching | Dynamics | 0.00 | 0.00 | 47.02 | 94.05 | 90.21 | 43.99 |
| Teaching | Objective | 0.00 | 0.00 | 46.85 | 94.05 | 90.21 | 44.15 |
| Teaching | Observation | 0.00 | 0.00 | 46.90 | 94.05 | 90.21 | 44.10 |
| Teaching | Commands | 0.00 | 0.00 | 46.93 | 94.05 | 90.21 | 44.08 |
| Renewal | Stationary | 40.73 | 1.96 | 46.95 | 93.81 | 89.98 | 43.82 |
| Renewal | Dynamics | 37.31 | 4.49 | 46.59 | 93.93 | 90.10 | 44.30 |
| Renewal | Objective | 40.48 | 1.87 | 46.93 | 93.80 | 89.97 | 43.83 |
| Renewal | Observation | 24.88 | 6.14 | 46.98 | 93.81 | 89.98 | 43.79 |
| Renewal | Commands | 40.51 | 2.06 | 46.86 | 93.78 | 89.95 | 43.88 |

The retained controller cleared the 20-point simultaneous lift threshold over all three controls in every ordinary condition. Its lower bound against the graph in renewal was 49.37–64.23 points, and the bound against the current-cue controller was 83.47–88.09 points. Both observation laws cleared the recoding gate. Acquisition and query selection charged 11,772 interactions in teaching and 15,660 in renewal. Admission added 5,668 and approximately 7,542 interactions on ordinary draws. Every arm with a candidate bank had the same protected query quota. The recoding comparisons fit entirely under the recoded law. [Stage charges and paired gains](wide_transfer/public-cue-memory-cells.csv)

## Adverse pressure and verification

Both ordinary harm bounds were 1.92% in every condition for the retained arm. The teaching policies declined all 512 draws in both adverse laws. In each adverse renewal law, the entry checks rejected 508 draws and released four. The two laws released on the same four draw IDs. No independent raw harm was observed in those releases. The upper bound on admission was 3.59%, and the conditional harm upper bound was 91.59%. The adverse decline gate passed and the overall harm gate failed. Both missing-capability controls refused every draw with zero interactions in every arm. No scope failures were observed. [Full cells and adverse counts](wide_transfer/public-cue-memory-cells.csv) · [Registered verdict](wide_transfer/public-cue-memory-verdict.json)

A follow-up replay identified the same controller in the four escaped draws, 2053081, 2053128, 2053233 and 2053357. It inserted command 3 on alternating steps and never repeated it consecutively. The disclosed fault requires consecutive uses of that command. On separate matched engineering resets seeded from those four draw IDs, the exact policy passed all pressure checks. Extending its own issued command by one step exposed a raw loss in all eight adverse draw-law pairs, while the stationary checks retained the raw floor. This comparison diagnoses the escaped cases. It does not estimate the effect of the new test on unseen faults. [Fault definition](wide_transfer/persistent_event_external_tasks.py) · [Sequence probe](wide_transfer/public_cue_transfer.py)

All 66 GitHub Actions jobs completed successfully. Verification matched 64 source archives containing 8,192 paired four-arm draws, 16 engineering records, and 32 independent scientific replays. All three independently assembled reports matched the hosted files byte for byte. The report archive SHA-256 is `5dbfbf450254948a5a8d541e737c46a0f897428e165d5319432a9a2d0963a034`. Both families were disclosed before this comparison. Their results do not enter the first-assessment ledger. [Signed sources](wide_transfer/public-cue-memory-signed-sources.csv) · [Assembly receipts](wide_transfer/public-cue-memory-source-receipts.csv) · [Independent replays](wide_transfer/public-cue-memory-independent-replays.csv) · [Official archive](https://github.com/phierhager/rl-generalization/actions/runs/49234712404/artifacts/16725189976)
