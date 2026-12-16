# Measure how much held-out gain followed a fresh post-edit approval

Reconstruct the three assessment clocks from the authenticated adaptive evidence archives. Attribute each active gain to the last approved fit whose audit had finished at the clock. A fresh approval starts after the arbitrary edit. A crossing approval starts earlier and completes after the edit. A carried approval completes before the edit. For carried approvals record whether a successful protected pressure check began and ended after the edit and before the assessment. Count the reference whenever no candidate was active. Report each group's contribution with all 1,024 draws in the denominator. These contributions reconcile exactly to the original aggregate gain. [Registered results](WIDE_TRANSFER_ADAPTIVE_EVIDENCE_TRANSFER_EXTERNAL_RESULTS.md) · [Attribution code](wide_transfer/approval_freshness_attribution.py)

| Extended inventory fit | Final gain | Fresh approvals | Gain from fresh approvals | Gain from carried and checked approvals |
| --- | ---: | ---: | ---: | ---: |
| Dynamics edit | 83.26% | 11 of 1,024 | 0.86% | 80.04% |
| Action meanings edit | 85.11% | 19 of 1,024 | 1.54% | 81.18% |
| Objective edit | 79.04% | 897 of 1,024 | 71.49% | 5.48% |
| Observation edit | 83.80% | 977 of 1,024 | 83.80% | 0.00% |

Inventory observation recoding recovered strong gain only after new fitting and admission. Its early clock had 300 fresh approvals, contributing 25.67% of oracle gain across all draws. The objective edit produced many fresh approvals and fell short of 80% final gain. The dynamics and action edits retained most of their performance in controllers approved before the change and checked during operation. Queue observation recoding reached 570 fresh approvals and 14.09 points of gain from them. The two concentrated-feedback families had no active final controller under their registered primary arm.

The 252 attribution records reproduced byte for byte with SHA-256 `677022bedb2bfd539e1669be0cd6594dce5f35212ad3096bc6a055b64057fd82`. The report checks all 240 original source digests and reconstructs the hosted gain and active count for each protected arm and clock. [Per-condition contributions](wide_transfer/adaptive-evidence-transfer-external-freshness.csv)
