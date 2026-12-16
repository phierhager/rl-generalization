# Live observation binding missed the transfer gate on independent families

The frozen rule passed six of ten registered gates. Twelve of 20 ordinary conditions met the joint 80% oracle gain and 5% harm target at both late checkpoints. None of the four nominated edits met it early, and no early or late condition met the registered joint 90% target. The failed gates were transferable binding, early joint gain and harm, late joint gain and harm, and preservation. [Frozen protocol](WIDE_TRANSFER_OBSERVATION_BINDING_TRANSFER_FREEZE.md) · [Authenticated report](https://github.com/phierhager/rl-generalization/actions/runs/49737424196/artifacts/16973057805) · [Full verdict](wide_transfer/observation-binding-transfer-external-panel-verdict.json)

| Observation edit | Inherited final gain | Fresh fit final gain | Binding alone final gain | Relative screen final gain | Relative screen early gain | Relative screen final lower bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Auctions, pure recoding | 66.08% | 73.15% | 44.91% | 73.19% | 30.51% | 70.57% |
| Hydraulics, pure recoding | 70.78% | 83.92% | 49.11% | 83.92% | 21.54% | 81.51% |
| Parcel sorting, information removed | 0% | 0.05% | 0% | 0.05% | 0% | −1.42% |
| Microgrid, recoding and objective changed | 87.45% | 85.55% | 85.57% | 85.55% | 32.62% | 83.11% |

In the two pure recodings, the split checks found a binding in 1,024 auction histories and 517 hydraulic histories. Binding alone recertified 312 and 240 by the final checkpoint. The relative-gain screen reduced these to four and zero, restoring 28.27 and 34.82 points of gain over binding alone. Its paired lower bound against fresh fitting remained below the registered five-point improvement in each cell. Parcel sorting produced 959 bindings and zero bound approvals. The microgrid combined edit produced six bindings and zero bound approvals. These traces establish that proposing and validating a mapping over logged readings can still leave too little control value to justify using the transported policy. They motivate a matched test of mapping accuracy, missing mappings and composition with a current fit. [All scored cells](wide_transfer/observation-binding-transfer-external-cells.csv) · [Repair stages](wide_transfer/observation-binding-transfer-external-stages.csv) · [Approval contributions](wide_transfer/observation-binding-transfer-external-freshness.csv)

Preservation failed outside the nominated pure recodings. The largest simultaneous lower difference against the inherited service was −16.84 points in cumulative hydraulic objective gain. Parcel dynamics reached a −15.81-point lower difference at both late checkpoints. [All scored cells](wide_transfer/observation-binding-transfer-external-cells.csv)

The highest conditional harm upper bound for the primary rule was 2.12% in misdirected auctions. It recorded 19 operating raw losses, all under an adverse law. Fresh fitting and binding alone also recorded 19 each, and the inherited service recorded four. All arms had zero paid, scope and assessment losses. The primary rule passed adverse withdrawal, exposure precision, harm, stationary alarms, scope and refusal. Both inadequate-protection controls refused every draw. [Operating incidents](wide_transfer/observation-binding-transfer-external-incidents.csv) · [Alarm attribution](wide_transfer/observation-binding-transfer-external-alarms.csv)

The hosted study finished at commit `4fe31cab19ed12b029b4c42fe42ddd26f3656f1d`. All 240 scientific archives covering 30,720 matched histories were authenticated, and the hosted report rebuilt byte for byte. All 112 independently replayed histories matched, including 30 engineering histories, 60 scientific shard boundaries and all 22 distinct loss histories. The report archive SHA-256 was `a187b9b4c684db95c9d55c2c835875f44e93b4771217af651ea5cd5de9009a9f`. [Verification](wide_transfer/observation-binding-transfer-external-verification.json) · [Signed sources](wide_transfer/observation-binding-transfer-external-signed-sources.csv) · [Independent replays](wide_transfer/observation-binding-transfer-external-independent-replays.csv)

## Early approval and candidate quality

In all four nominated edits, the primary arm's early active count equaled its count of fresh approvals by that clock. Inactive histories contributed zero gain. With full oracle gain whenever a policy was active, the early average would still have been limited to 41.41% in auctions, 25.68% in hydraulics, 0% in parcel sorting and 38.09% in microgrid dispatch. Among early active histories, measured mean gain was 73.69%, 83.85% and 85.65% in auctions, hydraulics and microgrid dispatch. Auction policy quality and approval timing both limited early gain. Parcel sorting produced a single fresh approval in the entire observed window. [Early timing records](wide_transfer/observation-binding-transfer-external-early-timing.csv)

| Observation edit | Fresh approvals by the early clock | Removing fitting time in the accounting | Removing wait and fitting time | Median fitting interactions | Median audit interactions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Auctions | 424 / 1,024 | 889 / 1,024 | 1,024 / 1,024 | 3,668 | 6,943 |
| Hydraulics | 263 / 1,024 | 765 / 1,024 | 1,024 / 1,024 | 4,060 | 7,685 |
| Parcel sorting | 0 / 1,024 | 1 / 1,024 | 1 / 1,024 | 4,060 | 8,410 |
| Microgrid dispatch | 390 / 1,024 | 847 / 1,024 | 1,024 / 1,024 | 3,836 | 7,261 |

Each accounting change holds the eventual candidate, other charges and audit outcome fixed. Reusing fitting evidence alone could move more eventual approvals before the early clock. In hydraulics the resulting count would still limit full-oracle average gain to 74.71%, and the parcel shortfall was dominated by a lack of successful candidates. Both timing reconstructions authenticated all source shards and produced identical output with SHA-256 `d2ad3c5d93919033ce5517312cd572d8bd653a2049a968e27178098fe468368c`. [Reproduction](wide_transfer/observation_binding_external_timing.py)
