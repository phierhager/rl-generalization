# Test whether predicting program returns improves program choice

Test a low-cost way to share return evidence across complete schedules. Fit a ridge model of how each command changes return at each tape position. Allow the effects to vary across the reset contexts supported by recurring observation gaps. Compare this with a direct table of measured program returns, with and without the same observed contexts. Require the structured model to cut prediction error by at least 2% in both protected fit folds. Then score its chosen policy on 64 new protected resets. No family supplies the position of a useful command, a context label, or a payoff formula. [Program model and assessment](wide_transfer/program_return_direction_development.py) · [Earlier context test](WIDE_TRANSFER_FREQUENT_GAP_SCHEDULE_DEVELOPMENT.md)

Run 72, 144 and 288 protected fitting resets on eight fresh draws per law in four disclosed families. Fully replayed outcomes quantify the mean change in independently assessed gain from using the structured score instead of the previous direct policy selector. [All 480 matched rows](wide_transfer/program-return-direction-development.csv)

| Family | 72 resets | 144 resets | 288 resets |
| --- | ---: | ---: | ---: |
| Irreversible stack routing | +10.79 points | +8.09 points | +0.28 points |
| Native Hive | +1.17 points | −0.75 points | +0.38 points |
| Continuous converter | −0.02 points | +0.01 points | +0.01 points |
| Stochastic grouping | 0.00 points | −0.04 points | +0.16 points |

The clearest early lift was in stack routing after the objective edit. The structural selector earned 79.12% of available gain after 7,416 fitting interactions and 88.33% after 14,832 fitting interactions. Each draw also used 1,236 reference interactions. The structured score learned little useful information about which plan to execute in the other three families.

At the largest stack budget, the structured forecasts reduced mean held-fold error by 30–55% across the five laws. They improved independent policy gain by 15.11 points under the objective edit and 1.37 after action remapping. They lost 6.67 points stationary, 4.24 after the dynamics change, and 4.16 after observation recoding. Few test errors may matter near the top of a search. If $e(p,x)=\widehat Q(p,x)-Q(p,x)$, the true regret of the maximizer of $\widehat Q$ at context $x$ is at most $e(\widehat p,x)-e(p^*,x)$, where $p^*$ maximizes $Q$. Uniform program prediction error weights those two errors among many others. The direct next comparison is to spend the same budget on complete-policy screening and see whether it detects the reversals before release. [Screening protocol](ONLINE_SCREENING_PROTOCOL.md)
