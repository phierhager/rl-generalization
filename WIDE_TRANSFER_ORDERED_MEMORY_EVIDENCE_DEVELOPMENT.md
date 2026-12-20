# Ordered memory preserves decision information in sparse terminal feedback

On the disclosed order-motif task, an ordered reading sketch raised the teacher-backed policy from 95.33% to 98.13% of oracle gain. Both representations earned zero when trained on terminal returns. None of the 256 shared training resets in the four fresh motif fits yielded a positive return, so the better representation still lacked evidence about the terminal decision. [Matched memory comparison](wide_transfer/ordered-reading-memory-development.csv)

| Disclosed case | Terminal fit, action memory | Terminal fit, ordered pairs | Teacher fit, action memory | Teacher fit, ordered pairs |
| --- | ---: | ---: | ---: | ---: |
| Rotary observation | 42.32% | 42.74% | 43.30% | 43.80% |
| Native routing actions | 98.50% | 99.10% | 99.20% | 99.20% |
| Photon counter dynamics | 85.73% | 85.90% | 98.52% | 98.52% |
| Order motif observation | 0% | 0% | 95.33% | 98.13% |

Keep the same vocabulary, fitting histories, regularization and feature width. Replace half of the hashed reading–command interactions with a sketch of ordered reading pairs at lags from one to eight. On a public reading outside the retained vocabulary, both policies use the local reference. The measured teacher cases get the public witness's action labels on the same logged histories; the terminal fits get the complete episode returns. Use engineering draw 2322659 and fresh disclosed draws 2322660–2322663. Each comparison shares 64 protected fitting resets and uses 32 independent protected assessment resets. All 64 rows reproduced byte for byte. [Fitting procedure](wide_transfer/ordered_reading_memory_development.py)

## Search for coherent programs before trusting a rare positive return

Share eight protected scouting resets, then spend 56 resets on each of three logging rules. Compare independently randomized commands with a fixed random reading policy per episode and with a fixed random ordered-history policy per episode. The latter two keep each program fixed while a trajectory unfolds. Screen the three strongest sampled programs from each coherent rule on renewed protected evidence. Use newly seeded protected assessments on the selected fixed program. Compare discovery under all three loggers and selected-policy quality between the two rules that produce a reusable program. Use engineering draw 2322699 and fresh disclosed draws 2322700–2322707. [Scouting implementation](wide_transfer/coherent_ordered_reading_scout_development.py)

| Disclosed case | Positive search resets, independent | Positive search resets, coherent reading | Positive search resets, coherent ordered history | Assessed gain, coherent reading | Assessed gain, coherent ordered history |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rotary observation | 448 / 448 | 379 / 448 | 355 / 448 | 6.62% | 6.51% |
| Native routing actions | 448 / 448 | 448 / 448 | 439 / 448 | 99.20% | 98.22% |
| Photon counter dynamics | 448 / 448 | 413 / 448 | 401 / 448 | 59.96% | 65.13% |
| Order motif observation | 0 / 448 | 0 / 448 | 1 / 448 | 0% | 0.34% |

The one positive motif search returned 86.31% of the oracle gain. Its independently assessed program averaged 2.70% over 32 resets. The complete-rollout search selected a program whose average return was much lower on independent resets. The ordered teacher diagnostic and this matched search distinguish a capacity to represent a good decision from evidence that identifies a good executable policy. All 96 search records reproduced exactly. [Matched search records](wide_transfer/coherent-ordered-reading-scout-development.csv)
