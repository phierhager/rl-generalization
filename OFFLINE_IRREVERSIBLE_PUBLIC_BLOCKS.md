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

## Nominate a program from the live fitting tape

On eight new draws per law, 2310150–2310157, fit the same block representation on the first eight existing protected scout episodes. When the complete fitting tape supports the pattern, offer a policy that chooses among three terminal-credit programs. The offer competes in the original screen with the existing fitting, protection and repair budget. A stage contradiction triggers retreat, and unseen contexts use the reference commands. The comparison keeps the original numeric chart learner and independent admission rules. [Live development implementation](wide_transfer/live_irreversible_public_block_development.py)

| Observation edit | Early gain with inferred blocks | Final gain, original | Final gain, inferred blocks | Fresh checked program approvals |
| --- | ---: | ---: | ---: | ---: |
| Irreversible Bloom filter | 14.12% | 12.42% | 51.31% | 7 of 8 |
| Native solitaire | 0% | 13.66% | 48.57% | 7 of 8 |
| Native Oh Hell | 13.43% | 7.19% | 37.56% | 5 of 8 |
| Dictionary compression | 0% | 0% | 0% | 0 of 8 |

The largest mean gain among laws with a program offer was 63.96%, on the Bloom filter objective law. Neither continuous-control comparison produced a block offer. On the 272 ordinary and adverse histories per arm, exposure occurred in 244 program histories and 210 original histories. No operating raw losses, assessment raw losses, paid losses or scope failures were recorded, and both inadequate-scope controls refused at zero spend. The disclosed cohort measures candidate acquisition and independent admission with existing clocks. A broader safety or near-oracle claim requires a held-out sample. All 548 records reproduced byte for byte. [Matched live records](wide_transfer/live-irreversible-public-block-development.csv)

## Explore with complete programs under the existing fitting budget

On fresh draws 2310240–2310247, keep the first eight scout episodes and the original live certification procedure. When those scouts identify a block, use the remaining fitting resets to explore complete programs. The shared arm draws a complete program per episode and plays it in each block. The shortlist arm spends the last fitting resets on block-level random assignments among three programs nominated from earlier scout returns when at least 16 episodes are available. The control retains the original exploration. Both new arms use the same protected fitting and release budgets as the control. [Exploration comparison](wide_transfer/live_block_exploration_development.py)

| Disclosed law | Final gain, original exploration | Final gain, shared programs | Final gain, shortlisted programs |
| --- | ---: | ---: | ---: |
| Dictionary compression, stationary | 7.68% | 20.83% | 22.26% |
| Dictionary compression, observation | 1.55% | 10.56% | 8.01% |
| Bloom filter, objective | 53.94% | 67.55% | 69.29% |
| Bloom filter, observation | 58.79% | 59.30% | 60.36% |
| Native solitaire, observation | 37.71% | 61.74% | 58.92% |
| Native Oh Hell, observation | 51.28% | 50.25% | 52.59% |

Shared exploration produced a fresh checked program in all eight solitaire recodings, compared with six for the original exploration. It produced four fresh programs in dictionary recoding, compared with one. Shortlisting helped some fixed-law means and gave smaller gains than sharing after both dictionary and solitaire recoding. Neither continuous comparator used the program exploration. Across the 208 operating and adverse histories per arm, observed exposure increased from 176 to 200 with sharing and 192 with shortlisting. No operating raw losses, assessment losses, paid losses or scope failures occurred, and both refusal controls spent zero. All 630 development records reproduced byte for byte. [Matched-budget development records](wide_transfer/live-block-exploration-development.csv)
