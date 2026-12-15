# Completed observation windows recover late control on disclosed service

The development comparison used fresh draws 2253850–2253857 from the disclosed censored-service and calibrated-parity families, plus both refusal controls. All arms used the same registered pressure checks, complete policy audits, interaction limits and edit clocks. The two additional arms share protected query and outcome budgets and change the feature used to propose a policy. One uses the receipt symbol. The other uses early arrival, later arrival and silence after a complete window. Every proposed policy still needs a fresh return screen and an independent audit. All 384 arm rows reproduced byte for byte. [Fixed-law candidate design](WIDE_TRANSFER_PAIRED_EVENT_AND_CENSORING_DEVELOPMENT.md) · [Live implementation](wide_transfer/censored_reply_service_development.py) · [Reproduced live rows](wide_transfer/censored-reply-disclosed-live.csv)

| Censored-service law | Early gain with timing | Final gain with timing | Final gain with receipt symbols |
| --- | ---: | ---: | ---: |
| Stationary | 91.95% | 91.95% | 54.47% |
| Dynamics | 0% | 94.40% | 40.32% |
| Objective | 0% | 94.40% | 42.08% |
| Observation | 0% | 94.40% | 55.41% |
| Actions | 0% | 94.14% | 27.94% |

The existing portfolio earned zero gain in censored service. Both additions preserved its gains and exposure across every parity draw. The timing-aware arm had no final active policy in either adverse law. Across the full roster there were zero observed raw operating losses, paid losses or scope failures. All 48 refusal outcomes spent zero interactions. Eight draws per condition leave the 5% harm target unverified. The timing-aware policies recovered in every changed ordinary draw, after an average 16,086 interactions under dynamics, objective and observation changes and 16,934 under action changes. The first alarms in those laws averaged 2,044 and 2,877 interactions respectively. The approved audits averaged about 6,200 interactions. This leaves a large early gap even with a high-quality fitted controller. [Replay data](wide_transfer/censored-reply-disclosed-live.csv)

## Exact information in one service request

An exact calculation isolates a request with three equally likely latent classes, the jitter and dropout of the disclosed simulator, and a correct commitment worth one. Two candidate laws swap which commitments pay for the two classes that give the same receipt symbol. With one completed window and randomized terminal actions, dropping arrival time gives the two laws identical distributions over the resulting logs, including rewards. Repeating the same query three times leaves those log distributions equal. Observing arrival time yields a total variation distance of 44.27% in the one-query randomized log. Arrival time alone with reference-only outcomes gives distance zero. [Exact probabilities](wide_transfer/censored-reply-offline-information.csv) · [Enumeration](wide_transfer/censored_reply_information.py)

With one completed window, the matched-law timing policy has 99.73% terminal accuracy. Under the swapped law the same policy has 33.33% accuracy. While both target mappings remain possible, the maximum worst-case terminal accuracy is 66.53%, even when arrival time is observed at execution. At equal prior weight on the two maps, the best conditional action maximizes their average. Randomizing uniformly among ties makes the two accuracies equal, so that average is also achievable in the worst case.

Two distinct completed queries yield 99.60% matched-law accuracy even with the receipt-symbol log, since complementary queries distinguish the otherwise aliased classes. The calculation gives decision limits for one request under this task's specified channel. It cannot supply a confidence bound on long-horizon deployment harm. The two levers it identifies are retaining the relevant measurements and collecting protected outcomes under interventions that separate plausible reward mappings.
