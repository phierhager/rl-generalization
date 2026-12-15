# Spend a program screen on decisions that differ

Two fixed programs can prescribe the same tape on some public reset contexts. Their return contrast is then zero on those contexts, even when both returns vary across episodes. Compare a screen using every complete return with one using only contexts where the two tapes differ. In a third arm, retreat immediately when the tapes agree and use the released interaction budget for more protected comparisons. The reset and retreat both count against the budget. With disagreement probability $p$, the overall return contrast is $p$ times the contrast on disagreeing starts. The sign can be tested using disagreeing starts. [Prior first-disagreement analysis](PRINCIPLE.md#audit-a-deviation-where-it-can-change-an-action) · [Disclosed experiment](wide_transfer/program_disagreement_screen_development.py)

On 16 fresh draws per ordinary law in four disclosed families, fit the same ranked and pooled program pair on 72 protected resets. Compare the three screen strategies with a cap of sixteen full trajectories' interaction cost. The two programs are assessed on 64 separate matched starts. Selection regret is the difference between the better assessed program on those starts and the one the screen chose. [All 960 matched outcomes](wide_transfer/program-disagreement-screen-development.csv)

| Family | Regret using all returns | Regret using disagreement returns | Regret with early retreat | Mean paid interaction savings with early retreat |
| --- | ---: | ---: | ---: | ---: |
| Irreversible stack routing | 2.32 points | 1.68 points | 1.56 points | 102 |
| Continuous converter | 0.15 points | 0.15 points | 0.15 points | 239 |
| Irreversible melody | 1.33 points | 1.33 points | 1.33 points | 295 |
| Continuous autofocus | 0.20 points | 0.20 points | 0.20 points | 365 |

In stack routing, early retreat increased the mean number of informative trials from 13.65 to 14.79. It reduced the number of choices that earned less than the model-ranked continuation from 23 to 17 of 80 draws. Its mean gain was 68.57%, compared with 67.80% when all paid comparisons entered the screen and 70.02% when the validated ranking was used directly. In the other three families, early retreat saved interactions while mean gain moved by less than 0.01 point relative to using all returns. Thus a more focused screen can deliver the same ranking at lower cost and can still be too noisy to justify changing the first choice under a short budget.

All 960 arm outcomes reproduced exactly and no protected screen recorded a loss. The complete policy and its pressure response still require an independent admission check.
