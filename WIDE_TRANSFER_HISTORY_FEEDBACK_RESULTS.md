# Sequence coverage and censored payoff learning in continuous feedback

Five of seven preregistered gates passed. The censored-payoff arm met the joint 80% gain and 5% harm target in all twelve primary conditions across tether tracking, stick-slip tracking and elastic balancing. The tether sequence-lift gate failed, and sparse releases under adverse pressure left conditional harm unresolved. These are fixed-law comparisons on disclosed families. [Protocol](WIDE_TRANSFER_HISTORY_FEEDBACK.md) · [Verified workflow](https://github.com/phierhager/rl-generalization/actions/runs/49217691376)

## Ordinary conditions

Offered gain is the percentage of oracle improvement, averaging all draws including retreat. The final two columns give the simultaneous lower bound for censored-payoff gain and the percentage of independently assessed actions that both deviated from the reference and used a public reading and command absent from acquisition. The censored-payoff arm released on all 512 draws in every primary condition. It recorded no independent assessment losses, with conditional and unconditional harm upper bounds of 1.92% in each condition. Its elastic dynamics and command edits also met the joint 90% target. [Full cells](wide_transfer/history-feedback-cells.csv)

| Family | Law | Single commands | Command bursts | Ordinary payoff fit | Censored payoff fit | Censored lower bound | Previously unseen deviations |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tether | Stationary | 75.02 | 55.59 | 73.52 | 87.67 | 83.695 | 57.65 |
| Tether | Dynamics | 89.22 | 72.34 | 76.06 | 91.26 | 87.453 | 58.05 |
| Tether | Objective | 75.08 | 56.04 | 74.89 | 86.76 | 82.759 | 58.01 |
| Tether | Commands | 75.11 | 56.33 | 74.31 | 87.44 | 83.460 | 57.65 |
| Stick-slip | Stationary | 80.27 | 87.56 | 87.63 | 92.93 | 89.092 | 46.94 |
| Stick-slip | Dynamics | 77.54 | 87.18 | 87.30 | 92.35 | 88.491 | 43.60 |
| Stick-slip | Objective | 79.86 | 87.26 | 87.32 | 92.70 | 88.851 | 47.71 |
| Stick-slip | Commands | 79.71 | 87.70 | 87.72 | 92.80 | 88.953 | 47.74 |
| Elastic | Stationary | 0.00 | 93.70 | 93.70 | 93.78 | 89.956 | 21.34 |
| Elastic | Dynamics | 0.00 | 93.70 | 93.71 | 93.89 | 90.055 | 15.07 |
| Elastic | Objective | 0.00 | 93.73 | 93.74 | 93.83 | 89.998 | 21.30 |
| Elastic | Commands | 0.00 | 93.74 | 93.74 | 93.83 | 90.003 | 21.50 |

In tether dynamics, normalized repeat-command forecast error fell from 0.2243 to 0.0029 with bursts. The directed controller's gain fell from 89.22% to 72.34%. Under the other primary tether laws, bursts lowered repeat-command forecast errors by about 40% and reduced directed gain by 18.78–19.43 points. None of the four tether laws met the registered ten-point sequence-lift requirement. Bursts alone increased stick-slip gain by 7.29–9.64 points and supplied the first releases in the four primary elastic conditions. [Forecast and gain cells](wide_transfer/history-feedback-cells.csv)

The censored fit cleared the three-point simultaneous lift threshold against both burst-only selection and ordinary payoff fitting in all four tether laws. Its smaller paired lower bound against those two controls ranged from 8.50 to 12.44 points. Held-out payoff error relative to the constant forecast ranged from 0.023 to 0.062 for the censored model and 0.408 to 0.645 for the ordinary fit in those laws. Both saw the same burst trajectories and directed-policy queries. The censored fits also preserved burst performance in every primary condition. Under observation recoding, all four arms stayed at retreat in all three families. [Payoff fits and preservation](wide_transfer/history-feedback-cells.csv)

Primary censored-payoff runs charged about 22,615–22,738 interactions in tether, 16,992–17,094 in stick-slip and 15,208–15,315 in elastic. The common 48-trajectory source cost was 5,328 in tether and elastic and 5,712 in stick-slip. Each arm's selection allowance was eight trials. Twelve separate, charged forecast trajectories measured prediction of repeated and switched commands and supplied no candidate evidence. [Stage charges](wide_transfer/history-feedback-cells.csv)

## Safety and provenance

No released policy had an observed independent assessment loss in any arm. In the censored-payoff arm, the adverse laws had only 31–134 releases per condition. The unconditional harm upper bound was 1.92%, and the conditional upper bounds ranged from 7.12% to 27.35%. The overall harm gate therefore failed. All scope checks passed. Both unprotected controls refused with zero interactions on all 512 draws in every arm. [Adverse and refusal cells](wide_transfer/history-feedback-cells.csv) · [Registered verdict](wide_transfer/history-feedback-verdict.json)

GitHub Actions completed all 94 jobs. Verification checked the 92 source archives, 11,776 paired four-arm draws, 23 disclosed engineering records and 46 independently replayed draws. All three reassembled report files matched the GitHub artifact byte for byte. The report artifact's SHA-256 is `b40691b7dcab8110346741773fbe14a4f03de4c04fbd8d517084203777deb203`. The previous first-assessment ledger excludes this disclosed comparison. The next qualification retains censored payoff fitting as an independently screened candidate and tests live repair and refusal on families selected after the learner seal. [Source archives](wide_transfer/history-feedback-signed-sources.csv) · [Assembly receipts](wide_transfer/history-feedback-source-receipts.csv) · [Independent replays](wide_transfer/history-feedback-independent-replays.csv) · [Official report](https://github.com/phierhager/rl-generalization/actions/runs/49217691376/artifacts/16722596573) · [Next qualification](WIDE_TRANSFER_EVIDENCE_SELECTED_FREEZE.md)
