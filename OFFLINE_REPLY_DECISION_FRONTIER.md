# Certify individual decisions before identifying the full decoder

In the reduced delayed-reply model, 48 complete offline replies supported 72.09% of oracle terminal credit when the learner waited for a unique decoder. Checking agreement only on the requested action raised gain to 80.74%. Carrying new replies forward during the episode raised it to 84.96%. All committed actions were correct under the specified model class. [Exact decoder setup](OFFLINE_REPLY_IDENTIFICATION.md) · [Decision comparison](wide_transfer/offline_reply_decision_frontier.mjs)

The setup supplies aligned ternary reply fields and a known command mapping. The latent decoder is one of 72 perfect radius-one codebooks. A latent codeword emits exactly one altered symbol. Each book that treats an observed reply as an unaltered codeword is therefore impossible under the specified observation law. Eliminate incompatible books after the offline data and preserve the surviving set. In the comparison, the controller either requires one surviving book, certifies a requested action when all books compatible with its current reply agree, or maintains one cumulative set by also using the earlier replies in the current episode. If a requested action remains ambiguous, use the reference action. Production rewards do not enter the inference. [Reproducible implementation](wide_transfer/offline_reply_decision_frontier.mjs)

| Complete offline replies | Unique decoder | Current-request consensus | Sequential consensus |
| ---: | ---: | ---: | ---: |
| 24 | 1.64% | 5.97% | 11.52% |
| 32 | 17.61% | 30.90% | 41.18% |
| 48 | 72.09% | 80.74% | 84.96% |
| 64 | 93.60% | 95.86% | 96.72% |

The table scores six commitments with terminal credit when at least five are correct. Each comparison uses 16,384 matched histories. A fresh repeat at 48 replies gave 72.49%, 81.05% and 85.34%. Requiring all six decisions to be correct lowers the sequential estimate at that same budget to 78.80%. Requiring four raises it to 89.39%. This measures the gain that decision-level identification releases from incomplete world knowledge in the specified class. Learning the endpoint command mapping and detecting an unmodeled hazard require separate evidence. [Primary comparison](wide_transfer/offline-reply-decision-frontier.csv) · [Independent repeat](wide_transfer/offline-reply-decision-frontier-independent.csv)
