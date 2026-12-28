# Complete observation proposals improved gain under independent screening

The checked proposal recovered 92.04% of oracle gain in auctions and 94.74% in hydraulics after the pure recodings. Its gains exceeded partial composition by 15.77 and 5.71 points, and fresh fitting by 18.19 and 6.28 points. The bank contained the complete correct decoding on all 16 draws in each family. The checked choice passed the gain, preservation, floor, scope and refusal gates. The payoff ranking itself missed its three-point gain gate against profile ranking. [Registered comparison](WIDE_TRANSFER_OBSERVATION_PAYOFF_BINDING_DEVELOPMENT.md) · [Authenticated hosted artifact](https://github.com/phierhager/rl-generalization/actions/runs/49747038265/artifacts/16975416179)

| Observation edit | Fresh fit | Partial composition | Profile ranking | Payoff ranking | Checked payoff ranking |
| --- | ---: | ---: | ---: | ---: | ---: |
| Auctions | 73.85% | 76.27% | 90.40% | 92.49% | 92.04% |
| Hydraulics | 88.47% | 89.03% | 95.82% | 95.61% | 94.74% |
| Parcel sorting | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Microgrid dispatch | 90.76% | 90.76% | 73.56% | 85.14% | 91.18% |
| Redundant placement | 35.47% | 50.35% | 35.47% | 35.47% | 50.35% |
| Stack balance | 70.66% | 99.25% | 70.66% | 70.66% | 99.25% |

The table reports screen-offered gain on independent assessment episodes. In both pure recodings all 16 draws passed each candidate's screen, so assessed and offered means coincide. Payoff ranking improved auction readout accuracy from 52 to 92 of 112 correspondences. It added 2.09 oracle points. In hydraulics accuracy fell from 135 to 119 of 144, and gain fell by 0.21 points. The large improvement against partial composition came from making complete mappings available. The choice among those mappings had a smaller effect on gain than on readout accuracy. [Scored cells](wide_transfer/observation-payoff-binding-development-cells.csv) · [Gate decisions](wide_transfer/observation-payoff-binding-development-verdict.json)

The independent screen selected the complete candidate in 11 of 16 draws in each pure recoding and in one of 16 after the coupled microgrid edit. Parcel sorting supplied no complete candidate after the sensor merger. Placement and stack retained partial composition. The checked rule had zero accepted draws with below-reference mean gain on the independent assessment. Both inadequate-protection controls refused all draws at zero spend. The next live comparison keeps the pressure and gain audits and independently compares checked profile ranking with checked payoff ranking. [All arm records](wide_transfer/observation-payoff-binding-development-arms.csv)

All 1,600 scientific arm records and 100 engineering records reproduced byte for byte. The result is a fixed-law, neutral-scope development comparison on disclosed families. [Verification](wide_transfer/observation-payoff-binding-development-verification.json)

## Measure the decisions affected by a decoding error

Replaying the two pure recodings on the same 16 protected fitting trajectories per draw reproduced all 64 signed ranking outputs. Score each proposed command under the archived policy with the true decoding, and divide the sum of its shortfalls from the top command by the archive model's total score range. In auctions, payoff ranking lowered this margin loss from 2.41% to 0.60%. In hydraulics it raised it from 0.79% to 1.25%. The directions agree with the independently assessed gain changes. [Decision trace reconstruction](wide_transfer/observation_payoff_decision_attribution.py)

Across the 32 paired comparisons, the true-decoding margin difference had a Spearman correlation of 0.82 with the assessed payoff difference, compared with 0.67 for the count of correct labels. The average and maximum margin error over plausible decodings used no evaluator mapping and had rank correlations of 0.31 and 0.33. Among 13 gain differences above one point in magnitude, the true-decoding margin had the right sign in all 13. The average and maximum compatible scores had the right sign in eight and nine. These are retrospective diagnostics on two disclosed families, measured on the logging distribution. Two runs reproduced all 64 records with SHA-256 `e18d3e24dafd542045d75ba51f8d04c68d7a0495d78bb0943c112b02786faff9`. [Margin and return records](wide_transfer/observation-payoff-binding-decision-attribution.csv)
