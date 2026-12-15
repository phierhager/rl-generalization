# Test asynchronous signal rebinding during live service

The held-out acoustic task exposed a gap in discovery. The frozen external learner recovered 13.42% of oracle gain after observation recoding and offered zero after an objective, dynamics, or action change. Development on the disclosed task recovered more than 94% of oracle gain in fixed laws using persistent votes from noisy signals. A live pilot suggests that fresh checks of the previous sensor and a small decision shortlist can shorten recovery. The proposed experiment asks whether that mechanism increases early and cumulative gain while maintaining the same protection and live exposure criteria. [External results](WIDE_TRANSFER_PUBLIC_HISTORY_REUSE_EXTERNAL_RESULTS.md) · [Live development](WIDE_TRANSFER_ASYNCHRONOUS_SIGNAL_LIVE_DEVELOPMENT.md)

## Frozen comparison

Use the previously disclosed acoustic simulator and the existing refusal controls for an unprotected interface. Acoustic laws are stationary, objective, dynamics, observations, actions, aliased, and misdirected. Pair each law across controllers with the same exogenous edit clock, assessment clocks, initial fit, and initial admission. Use 512 fresh scientific draws numbered 2226000–2226511 per law under a new namespace. Shard each law into four jobs. Run engineering on draw 2225999, which is excluded from all headline results.

- **Cold** rediscovers the channel and decision from protected data after withdrawal. All arms monitor paired return and check two successive incompatible signal histories. Within an episode, each arm aggregates the reports available by the last public request.
- **Rechecked** uses eight fresh channel and landmark observations to validate the previous sensor structure. It preserves the previous decision rule after a complete-policy check or refits the goal with checked sensing.
- **Rebound** also checks alternate commands when the old sensing command fails. It chooses queries that separate the permutations of the archived terminal command map. It uses at most 18 protected queries, a 0.95 shortlist threshold, at least two positive queries, and six separate checks of the complete proposed policy. If that shortlist fails, the learner attempts ordinary refitting. The shortlist threshold gates candidate selection and the final certificate still uses independent protected pressure and gain evidence.

Keep the fallback, loss envelope, protected action-pair pressure, fresh gain admission, live service allocation, and inherited assessment procedure. Sample the edit uniformly from 29,696 to 34,816 interactions. Measure early recovery at an independently sampled offset of 8,192–16,384, late recovery at 28,672–31,744, final gain at 32,768, and cumulative normalized gain over the 32,768 post-edit interactions. Use 16 assessment resets per active policy and count fallback as zero gain. Use the inherited one-sided binomial tail of 0.00005, including for refusal, stationary alarms and adverse activity. For early lift against rechecked, use the existing one-sided paired bounded mean at tail 0.0001 and range scale 4/3, also used for the inherited cumulative paired lift. [Implementation and scorer](wide_transfer/asynchronous_signal_rebinding_study.py) · [Workflow](.github/workflows/wide-transfer-asynchronous-signal-rebinding.yml)

## Preregistered gates for rebound

| Gate | Requirement |
| --- | --- |
| Early joint 80 | Every ordinary changed law has at least 80% gain by the lower bound at the early clock, with unconditional and conditional harm upper bounds at most 5%. |
| Late joint 80 | All five ordinary laws meet the same gain and harm criteria at both late clocks. |
| Early paired lift | Early gain lower lift over rechecked is at least ten points in at least two of dynamics, objective, and observations. |
| Cumulative paired lift | Cumulative gain lower lift over rechecked is at least five points in at least two ordinary edits. |
| Reused mapping | The first independently approved signal repair by the final clock uses the shortlisted decision map on at least 75% of draws in each of dynamics, objective, and observations. |
| Stationary preservation | Sampled, final, and cumulative gain lower lifts versus cold, plus final and cumulative gain lower lifts versus rechecked, are each at least −5 points. |
| Harm | Every acoustic law has unconditional and every estimable conditional harm upper bounds at most 5%. |
| Adverse decline | Final activity upper bounds in both adverse laws are at most 5%. |
| Stationary alarms | The alarm upper bound in the stationary law is at most 5%. |
| Operational scope | Zero paid losses and scope failures in every acoustic law. |
| Refusal | All arms decline both unprotected conditions without spending an interaction, with upper bounds of 5% on refusal failure. |

Report joint attainment at 90% separately, repair counts and delay among repaired runs, all clock gains and their bounds, cumulative gain, exposure denominators, and operating losses. A genuine cross-family claim requires a separate freeze preceding the choice of new tasks. This study tests a candidate mechanism on the disclosed acoustic family and does not count toward new family qualification.
