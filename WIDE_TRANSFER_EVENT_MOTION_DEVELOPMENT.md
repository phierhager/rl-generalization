# Observed event timing and hidden motion

The fixed-clock compiler needed a repeated interval and a public reading that encoded both coordinates. We tested those requirements on previously disclosed trailer and slosh capture tasks. At each interior reset event, a jittered version independently shifts the nominal time by an integer from −4 to +4 decisions. The observation edit in slosh masks speed while preserving quantized position at each decision. The observation edit in the trailer keeps both coordinates and recodes the reading. [Earlier feedback study](WIDE_TRANSFER_TRAILER_FEEDBACK_DEVELOPMENT.md) · [Task copies and comparison](wide_transfer/event_motion_development.py)

## Event timing

The event learner infers cue symbols and the latch command from a shared source before fitting motion. The first implementation required the same set of initial symbols in two source folds. The second nominated the union and required each symbol to appear at least twice at a detected boundary in each fold. It also checked the number of inferred events and minimum segment length. Motion fitting placed all segments of an episode in the same fold, tested predictions on a separate fold and attributed terminal payoff to the inferred cue-specific targets. Both methods used the same protected fitting allowance and downstream admission. [Event compiler](wide_transfer/event_segmented_feedback.py)

The initial comparison used draws 2096610–2096625. Under irregular timing the fixed-clock learner made zero proposals. The initial event rule produced an approved controller on 13/16 draws in each trailer law. Its mean offered gain was 74.52% of oracle improvement in the stationary condition, 71.67% in dynamics and 75.36% in observation. Slosh achieved 38.98% in the stationary condition. It achieved zero in the other two laws. The initial source check also missed valid recurring cues on some regular-timing draws, hurting the event learner in that setting. [Initial comparison records](wide_transfer/event-motion-development-dec14.csv)

The revised source check identified a frame on all 192 task, law and timing draws 2096680–2096695. Each table entry gives mean offered gain over 16 draws, including fallback after abstention, and approvals in parentheses. The irregular fixed-clock control again offered zero throughout. Separate process runs reproduced all 384 records of each timing comparison byte for byte. [Revised source records](wide_transfer/event-motion-verified-cues-dec14.csv)

| Task and law | Regular fixed clock | Regular observed events | Irregular observed events |
| --- | ---: | ---: | ---: |
| Trailer stationary | 91.29% (16) | 91.50% (16) | 92.88% (16) |
| Trailer dynamics | 88.92% (16) | 88.86% (16) | 90.74% (16) |
| Trailer observation | 90.38% (16) | 90.63% (16) | 92.19% (16) |
| Slosh stationary | 86.65% (16) | 86.97% (16) | 71.75% (13) |
| Slosh dynamics | 0% (0) | 0% (0) | 0% (0) |
| Slosh observation | 0% (0) | 0% (0) | 0% (0) |

In irregular slosh dynamics the revised compiler proposed in 15/16 draws, and all 15 failed the independent gain test. In masked slosh the failure remained upstream of admission. Recognizing event times addressed neither of these failures by itself.

## Velocity from observation history

The history learner uses two consecutive observations within an inferred segment. It evaluates compact affine decodings on two estimation folds, checks an eight-step controlled prediction against persistence on a third fold, and proposes only when the prediction error is at most one tenth of the persistence error. A fresh terminal-credit fit and the same exact-policy admission follow. The accepted decodings used scalar lattice spacings of 3 or 129 in the decoded readings. Admission concerns the executable controller and its gain. The decoded coordinates need only supply the checked predictive relation. [History model](wide_transfer/event_motion_observer.py) · [Paired assessment](wide_transfer/event_motion_observer_development.py)

On disjoint draws 2096650–2096665, the masked slosh comparison offered 87.39% of oracle gain at regular timing and 87.44% at irregular timing. Both cells approved 16/16 history controllers. Mean eight-step errors were 1.07% and 1.02% of persistence. All 32 paired current-reading runs abstained. Mean fitting cost was 16,848 interactions for the history learner and 7,020 for the current-reading comparator in these cells. For the full-readout stationary control, the scalar-history learner abstained in both conditions. The current-reading alternative offered 75.81% at regular timing and 77.84% at irregular timing, with 14/16 approved in each. A separate run reproduced all 128 records byte for byte. [Paired history records](wide_transfer/event-motion-observer-development-dec14.csv)

Every assessment in the three disclosed comparisons reported zero raw losses. Each condition has 16 draws, so observing zero losses still gives a per-condition one-sided 95% binomial upper bound of about 17.1% for any loss. The experiments use available event cues, a scoped pressure capability and a small checked class of local dynamics. They support a development decision to let both current-state and history-based models compete for fresh admission. Assessment of arbitrary-time deployment changes and held-out transfer is a separate experiment.
