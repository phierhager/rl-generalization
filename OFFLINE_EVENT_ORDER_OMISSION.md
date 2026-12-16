# Which omitted observations change the decision?

These calculations use the frozen simulator laws of the live event-order holdout. They concern agents with stipulated memory restrictions and otherwise known decision rules. They use no scientific outcomes. [Held-out task definitions](WIDE_TRANSFER_LIVE_EVENT_ORDER_EXTERNAL.md) · [Exact calculations](wide_transfer/offline-event-order-omission.csv)

| Mechanism and restriction | Chance of positive payoff | Expected fraction of oracle gain |
| --- | ---: | ---: |
| Native Tiny Hanabi, remember just the public convention or just the partner message in one deal | 50% | 50% |
| Nested closures, use the first opening's type at every close in each frame | 0.40% | 0.33% |
| Revocable reports, ignore 4.5% independent cancellations over eight commitments | 95.27% | 92.01% |
| Revocable reports, ignore 12% independent cancellations over eight commitments | 75.20% | 70.29% |

In the native game, the uniform partner type and the uniform public convention determine a message. Each reading alone leaves the private type uniform. Keeping both determines the native payoff-maximizing move. In the nested closure example, committing the first opening's type closes one of three openings correctly by construction in each frame. The other two types are independent. Across seven frames the number correct is seven plus a binomial count with 14 trials at probability one third. The payout requires at least 17 correct choices.

Ignoring a cancellation makes exactly one incorrect commitment when a cancellation occurs. With at most one error allowed, the remaining oracle fraction is the expected correct share weighted by the chance of satisfying that threshold. At a fixed 4.5% omission rate, the fraction falls from 92.01% at eight commitments to 81.70% at sixteen and 56.39% at thirty-two. A dynamics law that raises the omission rate to 12% reduces it to 70.29% even at eight. An assay for the decision can therefore test the exception rate and how its effects accumulate under the terminal rule. The longer horizons are exact comparisons under the same one-error allowance. [Reproduction](wide_transfer/offline_event_order_omission.py)
