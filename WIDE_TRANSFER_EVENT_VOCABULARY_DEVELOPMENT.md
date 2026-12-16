# Represent decisions that occupy few observation steps

Continuing the protected reference policy at unknown readings completed the reservation episodes and recovered zero gain. Many familiar readings were visited again. Their decision value remains unclear. Frequent observations can occupy much of the vocabulary while transient decisions occur only once per episode. Test a vocabulary that reserves half of its places for new readings observed after a run of at least two identical readings. Rank these onset readings by the number of independent fitting episodes containing them, and fill the remaining places by total visit frequency. [Continuation results](WIDE_TRANSFER_REFERENCE_THROUGH_UNKNOWN_DEVELOPMENT.md)

Both methods use the same 128 places, public stream features, reference continuation at unknown readings, 72 fitting episodes, and separate 32-episode policy scores. Both fit from terminal outcomes or, in a separate diagnostic, evaluator-supplied teacher actions. Measure support at teacher deviations on matched new episodes from the protected random policy. The teacher supplies neither the vocabulary nor the return-fitted policy. Report fitting and assessment charge, scope, reference use and gain.

Use engineering draw 2280399 and fresh scored draws 2280400–2280407. Use the same stationary and nominated laws for loads, flexure and reservations. Require that onset ranking covers at least 20 more points of teacher-deviation mass in both reservation conditions, raises the label-fit gain by at least 15 points in both, and raises return-fit gain by at least ten points in the nominated action edit. Require mean gain preservation within five points on the load and flexure controls. This test concerns where vocabulary is spent, including whether a detected opportunity carries useful feedback. [Implementation](wide_transfer/event_vocabulary_development.py)

## Results

| Reservation condition | Frequency support at teacher deviations | Onset support at teacher deviations | Onset teacher gain | Onset terminal gain |
| --- | ---: | ---: | ---: | ---: |
| Stationary | 0.00% | 40.38% | 23.40% | 18.55% |
| Action meanings | 0.00% | 38.45% | 24.36% | 17.89% |

Both frequency fits produced zero gain in reservations. Support was measured on separate uniformly randomized episodes and withheld from the learner. Both fits covered every recorded teacher deviation in the four load and flexure controls, with identical assessed gains per draw. All four development criteria passed. Every scored policy was able to use the declared protected reference on unsupported readings. The reservation gains remain below the 80% target and below the inherited live transition route's 25.49% point gain on the earlier action-edit cohort, which used different draws and a different service setting. [Earlier live comparison](WIDE_TRANSFER_REPEATED_HISTORY_TRANSFER_EXTERNAL_RESULTS.md)

The 192 matched assessment records reproduced byte for byte and recorded zero evidence-scope failures. The independent opportunity streams included 32 resets for each family, law and draw. The scored CSV SHA-256 was `e08199166fe74daa34e7fbdea5888b08b92722d27e1d3524e267138542d97e38`. [Paired records](wide_transfer/event-vocabulary-development.csv)
