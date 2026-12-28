# Which public evidence makes a new native offer learnable?

The held-out Morpion controller recovered 34.79% of oracle improvement after the objective change. The public-information witness knows the catalogue and can interpret each numeric offer identifier. The learner sees those identifiers without the catalogue. This development comparison changes what the learner can see and measures native decision prediction on unfamiliar boards. [Verified prior result](WIDE_TRANSFER_STRUCTURE_TRANSPORT_EXTERNAL_RESULTS.md) · [Original native adapter](wide_transfer/structure_transport_external_tasks.py)

Use the disclosed catalogue of 332 pairs of legal lines. In each of 64 predetermined splits, hold out 16 distinct displayed boards and use 4, 8, 16 or 32 other boards for fitting. Supply both candidate outcomes on fitting boards. Compare prediction from the mean payoff difference for the two offer positions with a ridge model that also sees the displayed board and the proposed lines' coordinates. Its features describe occupancy around the added point and partially occupied segments. They use neither future states nor legal moves after the choice. Score ranking of immediate legal options and the eventual native score under the fixed native continuation. Both outcomes are tied to the exact same candidate lines. [Reproduction](wide_transfer/native_offer_geometry_development.py) · [All split outcomes](wide_transfer/native-offer-geometry-development-dec14.csv)

| Fitting boards | Terminal score from offer position | Terminal score with geometry | Immediate options from offer position | Immediate options with geometry |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 53.52% | 54.46% | 50.59% | 55.49% |
| 8 | 53.94% | 58.07% | 51.95% | 62.37% |
| 16 | 56.19% | 62.90% | 56.32% | 69.41% |
| 32 | 59.23% | 69.55% | 57.17% | 76.85% |

The 32-board geometry model improved terminal ranking by 10.32 points and immediate-option ranking by 19.68 points. The former improved in 55 of 64 splits and the latter in 62. Each fitting size used the same test boards per split. The 4,574 predictions per table cell include repeated boards across splits, so these are descriptive comparisons. The estimates apply to offline rankings with supplied geometry and paired labels. Online structure discovery, certified gain and harm remain open for this interface.

## Exact benchmark for opaque remapping

Consider a related decision problem with \(M\) equiprobable identifiers for one irreversible decision. Suppose a protected reset reveals the correct command for each visited identifier. Let an edit independently reverse each earlier command meaning with probability \(d\le 1/2\). After \(n\) randomly sampled labeled offers, the mean mass with an identified command is \(a=1-(1-1/M)^n\). Outside this mass, using the previous command has error probability \(d\). If the learner acts in unknown mass \(u\), including all resolved offers minimizes conditional risk at \(du/(a+u)\). To keep this risk at most \(\epsilon\), the largest usable unknown mass is \(\min(1-a,\epsilon a/(d-\epsilon))\) for \(d>\epsilon\), and \(1-a\) otherwise.

With gain one on a correct decision, loss \(\lambda\in[0,1]\) on a wrong one and zero from retreat, the resulting expected gain is \(a+[1-(1+\lambda)d]u\) before accounting for the operating share. For illustration, use 332 identifiers, four labeled offers per 114-interaction reset, \(d=1/2\), \(\lambda=1/4\), a 95% operating share and the 5% harm constraint. At an 8,192-interaction fitting budget even these full labels identify 57.54% of the mass and allow 56.94% of oracle gain at the operating share. The 80% and 90% targets require 15,618 and 23,484 interactions respectively. A shared deterministic flip with fully known previous bindings can be identified with a single revealed label.

The remapping calculation describes an independent-edit model. The actual native experiment retains its original objective-change rule. The comparison identifies a constraint on claims of transfer. An oracle can score a fresh identifier perfectly while the feasibility of approaching it from limited experience depends on whether unvisited decisions share structure whose consequences the learner can test.
