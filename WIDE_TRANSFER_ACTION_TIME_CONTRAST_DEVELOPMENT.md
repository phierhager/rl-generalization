# Does changing the observation locate consequential decisions?

In five disclosed families, compare three ways to choose eight decision times. One spreads the decisions evenly. One prioritizes times when the observation often changes. The third uses randomized commands to estimate which times admit the greatest influence on the subsequent observation. Twelve protected reference histories supply a nuisance-stride estimate when the same stride recurs in both folds. Forty-eight separate protected trajectories supply independent uniform command assignments. The intervention score sums the cross-fold products of rank effects on the future reading, its increment, and whether it changes, at lags one and four. [Scouting and replay code](wide_transfer/action_time_contrast_development.py)

On one separate protected reset per draw, let a fixed, law-aware public witness control the episode. Substitute the next allowed command in cyclic order at each selected time, either once or for four consecutive commands. Compare each substituted execution with the same unmodified witness on the matched reset. The results normalize absolute terminal return differences by the improvement available above retreat. The observation rankings use the scouting stream alone. Each cell averages 320 comparisons across eight draws and five ordinary laws. [Law-level data](wide_transfer/action-time-contrast-development.csv)

| Family | One substitute, evenly spaced / activity / action contrast | Four substitutes, evenly spaced / activity / action contrast |
| --- | ---: | ---: |
| Native Hive | 1.10 / 2.13 / 1.96 | 3.26 / 6.95 / 3.35 |
| Continuous converter | 0.59 / 0.70 / 0.65 | 2.27 / 2.73 / 2.50 |
| Irreversible stack routing | 0.00 / 7.46 / 42.96 | 0.00 / 51.10 / 48.46 |
| Stochastic grouping | 12.50 / 62.50 / 0.00 | 37.50 / 73.12 / 6.88 |
| Irreversible melody construction | 4.70 / 0.00 / 6.92 | 4.70 / 36.20 / 17.82 |

In stack routing, 57.50% of single substitutions found by the action contrast changed terminal gain by at least five points, compared with 11.25% for observation activity. In grouping, the action contrast had no single substitution at that threshold and observation activity found 62.50%. Strong observation responses can identify sensing commands whose replies the witness can replace with later evidence. Changing four commands also shifted the ranking in melody construction. Return relevance depends on how the continuation uses observations and on how many decisions change together. [Earlier continuation comparison](WIDE_TRANSFER_TERMINAL_DECISION_CONTRAST_DEVELOPMENT.md)

The two local executions on draws 2244600–2244607 reproduced all 9,600 raw contrasts byte for byte. The raw CSV SHA-256 is `77ba651ec370b27164febaac7dac88d9f306f877e1c17bdbfe13f87ae5627d69`. These are disclosed mechanism measurements on protected resets with the continuation supplied. The comparison leaves transfer with learned continuations and safety of live deployment untested.
