# Learn whether opening actions make later evidence useful

Use independently checked public event roles to learn an opening action and a final response from complete returns. Compare independent action assignments by role cycle with coherent assignments retained across each protected episode. Both exploration arms repeat the opening command at intervening events, and choose a distinct response at the final role. Give both the same number of protected training episodes. The four-arm factorial comparison also varies whether fitted responses use the first and most recent earlier event or use only the present event and opening action. This isolates the value of recording a coupled sensing and response program from the value of using the evidence in the fitted representation. [Exact sensing comparison](OFFLINE_OBSERVATION_CONTROL_INFORMATION.md) · [Role discovery](WIDE_TRANSFER_ORDERED_ROLE_DISCOVERY_DEVELOPMENT.md)

Fit terminal credit with centered episode-level summaries of the executed opening and final actions and the public history. Share credit through categorical terms and a relative rank feature over the observed role vocabularies. Maintain a minimum of two observations of the opening, final reading and response combination before using it. For each possible opening, evaluate fitted response value over the subsequent histories actually reached with that opening and choose the largest. Reserved replays exposed fit histories with no complete recognized role cycle. Keep their complete returns and use zero role features for those histories. Fit only when at least 75% of protected fitting resets contain some complete recognized cycle. Use the same fallback and the same two role-check folds in every arm, then independently assess each resulting policy. [Policy, data and comparisons](wide_transfer/disclosed_role_conditioned_credit.py)

Use all eleven disclosed ordinary cases from the role study, reserve 2326399 for engineering, and use 2326400–2326407 for matched evaluation. Fit with sixty-four protected resets and assess each fitted policy on twenty-four independent protected resets. Cases that fail the role check contribute zero gain. Test for a five-point increase from independent reactive credit to coherent history credit in at least two different family mechanisms and 80% assessed gain in at least two nominated changed conditions. Preserve long-horizon evidence from all resets and report only assessed gain and protected scope in this development comparison. [Fixed draws and thresholds](wide_transfer/disclosed_role_conditioned_credit.py)

## Results

History-conditioned credit improved gain in the two native mechanisms. Coherent exploration with history credit raised command-remapping gain from 70.80% to 78.36% in Sheriff and from 49.45% to 97.63% in triadic matching. Both passed the point five-point lift check. The two-condition 80% target failed because only triadic matching reached it. [Matched protected assessments](wide_transfer/disclosed-role-conditioned-credit.csv)

| Case | Independent reactive | Independent history | Coherent reactive | Coherent history |
| --- | ---: | ---: | ---: | ---: |
| Sheriff stationary | 68.18% | 82.91% | 68.43% | 76.39% |
| Sheriff command remapping | 70.80% | 72.02% | 69.69% | 78.36% |
| Triadic matching command remapping | 49.45% | 93.20% | 49.84% | 97.63% |
| Laminate stationary | 43.17% | 43.17% | 24.82% | 24.82% |
| Laminate objective | 6.42% | 6.42% | 0.00% | 0.00% |

Laminate produced two stationary fits with coherent assignments versus seven with independent assignments. The single viable changed-objective fit came from independent assignments. The learned grammar survived the scout validation more often than it remained usable under the fitting assignments. All native fit rollouts completed recognized role cycles in both exploration arms. Both history arms had zero gain in six of the eleven disclosed conditions. Results include the missing offers in condition averages. All 352 complete arm records reproduced byte for byte. [Coverage and gains](wide_transfer/disclosed-role-conditioned-credit.csv)
