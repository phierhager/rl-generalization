# Exact frontier with aliased delayed replies

Two protected actions request acknowledgments from separate sources. A commitment succeeds when both sources have acknowledged within the preceding freshness window and the latest acknowledgment comes from the requested source. The learner observes whether a reply arrived. A named reply also identifies its source. The fresh history can certify the decision whenever every pending-reply assignment compatible with that history meets the commitment condition. [Exact solver](wide_transfer/offline_aliased_reply_frontier.py)

Each request is censored with probability 20%. In the immediate configuration, other replies take one step. In the delayed configuration, a request replies one step later with probability 40% and two steps later with probability 40%. When two replies would arrive together, the earlier request keeps the slot. The solver uses exact probabilities and computes the best adaptive decision rule over three, five or seven probe decisions. The isolated rule waits whenever a previous request could still have a pending reply. It uses the same anonymous feedback as the unrestricted anonymous rule.

| Delayed case | Named replies | Anonymous replies | Anonymous with isolation |
| --- | ---: | ---: | ---: |
| Five probes, two-step freshness | 88.58% | 80.64% | 74.88% |
| Five probes, four-step freshness | 94.59% | 92.03% | 83.20% |
| Seven probes, one-step freshness | 70.94% | 56.76% | 56.58% |

The values are the fractions of histories certified by the best safe rule in each class. A second rational solver used absolute timestamps and an explicit queue for each possible history. It matched all 54 cells. All three information interfaces were equivalent in the immediate configuration because the previous request identifies the source of any new reply. [Complete data](wide_transfer/offline-aliased-reply-frontier-dec14.csv)

This model makes two distinct limits measurable. Under five probes and two-step freshness, hiding the reply source lowers the frontier by 7.94 points. Requiring all anonymous requests to be isolated costs another 5.76 points, enough to miss the 80% target in this case. At one-step freshness, even seven named observations fall short of 80%. A learner can sometimes overlap requests and still certify the required ordering from the histories they permit. This conclusion uses the stated delivery and censoring class. Acquiring or rejecting that class requires independent evidence. [Related disclosed reply experiments](WIDE_TRANSFER_CHECKED_OVERLAP_DEVELOPMENT.md)

## Learn anonymous reply histories in the disclosed service

A development copy of the dual-service task masks the producer of every report and retains the stochastic timing, terminal objective and protected interface. The learner first uses isolated queries to infer the shared response alphabet and supported lags. It tracks every assignment of recent anonymous replies to pending requests under the checked lag model. It issues a handoff only if every remaining assignment has two fresh positive reports and the required latest producer. The comparison either permits new queries while a previous request may be pending or waits for that request. Both use identical fitting budgets and independent exact-policy admission. [Policy and evaluator](wide_transfer/aliased_overlap_development.py)

All 160 runs on draws 2098860–2098875 cleared admission, with zero observed raw assessment losses. Under the delayed dynamics law, allowing query overlap earned 94.09% of oracle gain versus 93.79% with isolation. Both methods earned 94.37% in the other four laws. The modest difference in this service is consistent with its longer overlap window, which leaves time to wait for pending replies. A separate process reproduced all records byte for byte. The data support history-based control after the producer label disappears in this disclosed family. They leave the advantage under tight timing to the exact model above and to future independent empirical tests. [Anonymous-reply assessment records](wide_transfer/aliased-overlap-development-dec14.csv)
