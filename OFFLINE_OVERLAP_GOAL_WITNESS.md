# When a censored overlap log identifies the goal

In the held-out dual-service task, every initial gain audit remained unresolved. Consider the disclosed dynamics of one round. Two independent services become ready at integer times from 4 through 8 and remain ready for at least 12 decisions. In the delayed law, the second service starts one step later and some replies take two decisions. The reward from an irreversible handoff depends on both services being ready and the most recent positive reply naming the desired service. The two candidate objectives agree on the observations and on the response to every poll. They disagree about which positive reply should precede handoff. [Held-out result](WIDE_TRANSFER_SHARED_PROGRAM_EXTERNAL_RESULTS.md) · [Task and public witness](wide_transfer/shared_program_external_tasks.py)

A handoff while both services are guaranteed ready identifies the objective when a positive reply has arrived. The known readiness envelope gives decisions 8–15 in the ordinary timing and 9–15 in the delayed case. With a known positive reply, either success or failure during that interval distinguishes the objectives. Failures with neither a known readiness overlap nor a positive reply can be explained under both objectives.

The exact calculation propagates the probability of a positive reply through censoring, delay and one-reply-per-step delivery. The uniform logger independently chooses among idle, the two polls and handoff. The fixed late logger uses the same random non-handoff commands until the last guaranteed-overlap decision. The directed logger polls one service during the overlap and hands off as soon as a positive reply arrives. [Exact calculation](wide_transfer/offline_overlap_goal_witness.py) · [All twelve cells](wide_transfer/offline-overlap-goal-witness-dec14.csv)

| Readout law | Uniform witness probability | Uniform logs for 95% | Fixed late witness probability | Directed witness probability |
| --- | ---: | ---: | ---: | ---: |
| Stationary | 10.75% | 27 | 99.97% | 99.999998% |
| Censored | 10.29% | 28 | 99.81% | 99.9975% |
| Delayed | 7.53% | 39 | 99.87% | 99.9998% |
| Censored and delayed | 7.22% | 40 | 99.50% | 99.9706% |

The fixed late and directed loggers both exceed 95% probability of obtaining a witness in one isolated round under every law. An independent simulator reproduced the twelve probabilities within five Monte Carlo standard errors using 600,000 episodes per cell. The largest absolute difference was 0.10 percentage points. The reported uniform requirements give the sufficient sample count for this witness.

These counts assume the readiness envelope, delivery semantics and positive report identities are already known. They evaluate an information-acquisition rule for the terminal objective. A learned policy still needs to infer or validate those prerequisites from protected interactions, then certify its own gain. The held-out learner's gain failure and the high witness rates under timed logging motivate testing whether a learned overlapping window can be checked and exploited without supplying the timing law.
