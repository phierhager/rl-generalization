# Choose measurements by the decisions they can certify

In two disclosed finite problems, an adaptive search that optimized certified return used a fixed query budget more effectively than a search that optimized identification of the hidden state. When the model excluded a harmful direction, the same focused search could increase its unsafe commitments. [Exact solver](wide_transfer/offline_decision_queries.py)

Each offline history starts with a finite set of compatible states or worlds. A protected measurement partitions that set by its possible observations. At a stopping point, select the action with the largest expected gain among actions that yield strictly positive gain in every compatible world, or use fallback. One query tree maximizes this terminal decision value under the uniform compatible-world prior. The comparison tree minimizes expected log version-space size and uses the same terminal certificate. Both trees may stop early. The action-gap experiment permits deployment only on actions outside the initial log and outside the selected queries.

| Disclosed population and hypothesis space | Query budget | Decision-directed oracle gain | Identification-directed oracle gain | Decision-directed harms / deployments |
| --- | ---: | ---: | ---: | ---: |
| Quantized motion with bounded acceleration | 2 | 42.25% | 12.64% | 0 / 145 |
| Quantized motion with jerk allowed in the certificate | 2 | 2.73% | 1.70% | 0 / 25 |
| Quantized motion with jerk excluded from the certificate | 2 | −5.37% | −2.42% | 170 / 260 |
| Four-action gap with matched hypotheses | 2 | 92.68% | 85.37% | 0 / 11 |
| One-action gap excluded from the certificate | 2 | 81.98% | 72.07% | 1 / 14 |
| One-action gap included in the certificate | 2 | 12.61% | 9.91% | 0 / 2 |

For motion, the starting log gives only the current position in width-three bins. Safe queries can read past positions or an unrelated five-valued coordinate. A possible jerk changes twelve-step decision value while leaving the readings at times −1, −2 and 0 unchanged. The larger compatible-state set sharply reduces certified gain. In the accelerated population with no jerk, allowing its possibility leaves every action uncertified with up to three queries. Under the jerk population, the smaller certificate detects only 15 incompatible histories with two queries, while 170 of its 260 commitments are harmful. A compatible history alone gives weak evidence that the model includes the decision-relevant direction. [Motion observability](OFFLINE_MOTION_HISTORY_CERTIFICATE.md)

The gap instance has 15 ordered actions with safe logged endpoints. Positive payoffs are largest near the center and any excluded gap action incurs a loss. The smaller hypothesis space permits one four-action gap or none. The larger one adds possible singleton gaps. After two queries the larger space certifies just two unqueried actions across 14 worlds when the true gap is a singleton or absent. This reflects the indistinguishable uncovered locations that can conceal harm. [Exact interval frontier](OFFLINE_GAP_CERTIFICATE.md)

The two executions produced byte-identical records for all 64 comparisons. An independent enumeration of every query and action tree in 256 small cases matched the optimized decision values. The finite experiments treat protected queries as available at a fixed maximum count and charge no return cost for observing their outcomes. Their zero-harm findings apply to the populations enumerated and the declared hypothesis sets. [All records](wide_transfer/offline-decision-queries-dec14.csv)
