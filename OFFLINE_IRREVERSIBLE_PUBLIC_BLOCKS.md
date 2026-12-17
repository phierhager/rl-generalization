# Recover public commitment stages from complete scout episodes

The protected terminal-credit experiments supplied each decision’s position in a block and the public context that opened it. The same context and stage grammar can sometimes be recovered even when the observations have opaque labels and the decision times vary. This development study changes how the stage layout is obtained and keeps the payoff fit and policies matched. [Earlier terminal-credit results](OFFLINE_IRREVERSIBLE_CREDIT_ORDER.md)

Use the first four complete neutral scout episodes to identify the dominant idle symbol and a unique recurrent pattern on the remaining symbols. The pattern must open with a varying context and finish with the same ordered, distinct stage symbols. Require at least three complete blocks per episode and verify the full pattern on four separate scout episodes. Then fit an additive whole-episode return model for the inferred blocks. Retain three complete command programs, collect randomized block choices among them and fit a correction on their terminal returns. Commands come from the existing protected program interface. Both the inferred and supplied-layout arms charge the same scouting and fitting budgets. [Development implementation](wide_transfer/irreversible_public_block_development.py)

On eight fresh draws per law, 2310090–2310097, the inferred layout matched the supplied layout in all 96 cases. It stayed valid on all 1,536 independent assessment resets. The check declined all 16 continuous-control comparisons from shunt damping and intermittent carrier tracking. It also declined all 96 copies of the positive cases with two stage symbols transposed in one held-back scout block. [Complete records](wide_transfer/irreversible-public-block-development.csv)

| Mechanism | Mean protected gain with recovered stages |
| --- | --- |
| Irreversible Bloom filter | 68.45% stationary, 73.72% under the objective law, 69.87% under recoding |
| Native solitaire | 70.29% stationary, 71.00% under changed actions, 77.45% under recoding |
| Dictionary compression | 20.35% stationary, 35.11% under the objective law, 29.17% under recoding |
| Native Oh Hell | 80.61% stationary, 77.02% under changed actions, 72.50% under recoding |

The returns matched the hand-labeled comparator for every draw and law. Each positive case spent 1,208 scout interactions and another 9,664 interactions on terminal-payoff fitting and review. These disclosed tasks share an action-independent public stage schedule. The protected return assessment concerns candidate quality before live admission, change detection or safety certification. The low compression gains remain after removing stage-identification error. All 208 records reproduced byte for byte. [Matched results](wide_transfer/irreversible-public-block-development.csv)
