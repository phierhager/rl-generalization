# Validate how much observation history a decision needs

A terminal decision can depend on the whole observation history, its final part, or its latest reading. Compare those choices using identical public data and independent protected admission. The learner receives a variable-length report stream, the randomized terminal command and its outcome. It fits a command map for each of five memory windows and selects a window by its estimated return on separate randomized terminal assignments. The choice then faces a fresh direct audit of 256 commitments. Fallback earns zero, a correct commitment earns one, and an incorrect commitment earns minus one and counts as harm. [Implementation](wide_transfer/validated_memory_window_development.py)

The controlled laws use a persistent hidden class, an unannounced renewal before the decision, an unreliable late burst while the objective stays tied to the older source, and a stochastically drifting class with accurate recent readouts. An unidentified control makes the desired command independent of the public stream. The law and latent state are hidden from the learner. The same ordinal command codes and model search are used in all conditions, with a fresh random command map in each draw. The oracle receives the scoring class. It improves by one point over fallback whenever it acts.

With 192 fitting histories and 256 selection histories, the adaptive arm certified all 96 informative draws. It used the full history in the persistent and unreliable-burst laws, seven or fifteen reports after renewal, and one report under drift. No fixed window certified all four laws. All arms refused every unidentified draw. [First cohort](wide_transfer/validated-memory-window-development.csv)

On fresh draws 2229400–2229423, repeat with 48 fitting histories and 32 selection histories. Keep every other parameter, including the independent audit, fixed.

| Law | Full history gain | Seven-report gain | Latest-report gain | Validated window gain | Validated windows certified |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistent | 100.00% | 99.46% | 0.00% | 100.00% | 24/24 |
| Renewed | 0.00% | 99.39% | 0.00% | 95.28% | 23/24 |
| Unreliable late burst | 100.00% | 0.00% | 0.00% | 100.00% | 24/24 |
| Drifting | 0.00% | 0.00% | 98.75% | 98.75% | 24/24 |
| Unidentified | 0.00% | 0.00% | 0.00% | 0.00% | 0/24 |

The table includes fallback on refused draws. In the smaller cohort, one renewal draw selected the latest reading and failed the audit. Across accepted adaptive draws the largest audit harm upper bound was 4.93%, and the largest measured harm rate on any separate assessment of 2,048 commitments was 0.93%. These are development results for a single terminal decision with observed randomized support. The fixed 256-reset audit remains a substantial share of the interaction cost. Both 480-row cohorts reproduced byte for byte. [Eighty-history cohort](wide_transfer/limited-validated-memory-window-development.csv)
