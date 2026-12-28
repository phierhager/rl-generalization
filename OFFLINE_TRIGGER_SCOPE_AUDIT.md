# Test whether a trajectory guard covers the real fault

Keep the disclosed controlled dynamics and reward-binding procedure. The unknown fault can start after two, three, or four consecutive equal-bit repairs. Include a law with no loss and an outside-class law where the first such repair is enough. In each hazardous law the loss chance is 35% on eligible paths. Each logged terminal loss can disprove any scope that excludes its path. [Original guard](OFFLINE_CONCURRENT_CAUSAL_GUARD.md) · [Scope audit implementation](wide_transfer/offline_trigger_scope_development.py)

The broader scopes also predict the distribution of failures within their eligible paths. Conditional on the logged trajectories and the total number of losses, independent losses with a common per-trigger rate are uniform over subsets of covered paths of that size. Test whether too many losses are concentrated in a nested narrower scope with a one-sided exact hypergeometric tail. Allocate 2.5% to the comparisons within the true scope and 2.5% to its binomial loss-rate upper interval. The probability that the true conditional loss law escapes the retained bounds is at most 5% at each fixed log size if a declared scope is correct. Choose the veto with the best lower gain among those meeting 5% conditional harm across the surviving scopes. Retreat when every scope is rejected. [Complete decision rule and testing procedure](wide_transfer/offline_trigger_scope_development.py)

| True trigger with 128 episode-mapping logs | Fixed third-step veto actual gain | Failure support only certified gain | Nested audit certified gain | Nested audit above 5% true harm |
| --- | ---: | ---: | ---: | ---: |
| One repair, outside the declared class | 41.20% | 0.00% | 0.00% | 0.00% |
| Two repairs | 46.71% | 59.12% | 58.77% | 0.00% |
| Three repairs | 76.65% | 59.12% | 65.54% | 1.17% |
| Four repairs | 76.65% | 59.12% | 66.55% | 0.00% |
| No loss | 76.65% | 59.12% | 59.12% | 0.00% |

The fixed third-step veto had 34.90% true conditional harm when the first repair could trigger the fault and 30.49% when the second could. With 16 paths, the scope audit still selected above-cap policies in the outside-class law on 38.48% of episode-mapping cohorts and 3.71% of independent-command cohorts. It refused every draw in that law by 128 paths under either logger. For true third-step faults at 128 episode-mapping logs, the audit excluded the correct scope on eight of the 512 draws and exceeded 5% true harm on six. [All matched outcomes](wide_transfer/offline-trigger-scope-summary.csv)

The logger with more paths through a deep trigger had less evidence about faults that occur earlier. Exact trajectory enumeration gives 12.55% probability of a streak of at least three under episode mappings, compared with 3.13% under independent commands. Independent commands give 52.72% probability of an isolated eligible repair, while episode mappings give 17.06%. For the outside-class law with 35% loss per trigger, those isolated paths give 95% probability of observing at least one contradiction after 15 independent-command paths or 49 episode-mapping paths. The counts are conditional on the disclosed logger and dynamics. Distinct sampling objectives can be required to refine an admitted model and to falsify its scope. [Exact logger calculation](wide_transfer/offline_trigger_scope_development.py)

All 76,800 rows on disclosed draw IDs 2247500–2248011 reproduced byte for byte. The raw CSV SHA-256 is `692ac800bccceeb2151dd440a240715446b382dd1308928b9022ff3d8c18d13f`.
