# Direct fresh-fit challenges passed the live development gates

Both challenged rules passed their registered gain, preservation, retention, safety comparison and refusal gates. The profile-ranked challenge reached 86.67% of oracle gain in auctions and 88.89% in hydraulics at both late clocks, improving on fresh fitting by 10.69 and 7.47 points. The payoff-ranked challenge reached 89.12% and 90.87%. These are fresh draws from disclosed families. [Registered live protocol](WIDE_TRANSFER_OBSERVATION_REFIT_CHALLENGE_DEVELOPMENT.md) · [Authenticated report](https://github.com/phierhager/rl-generalization/actions/runs/49750619270/artifacts/16976287321)

| Condition | Fresh fit final gain | Prior checked payoff final gain | Profile challenge final gain | Payoff challenge final gain | Profile challenge early gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Auctions, pure recoding | 75.98% | 89.04% | 86.67% | 89.12% | 44.86% |
| Hydraulics, pure recoding | 81.41% | 90.87% | 88.89% | 90.87% | 30.08% |
| Parcel sorting, information loss | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Microgrid, recoding and objective edit | 85.61% | 86.13% | 85.61% | 86.13% | 42.82% |
| Stack balance, objective edit | 73.42% | 73.42% | 73.42% | 73.42% | 25.89% |

The profile challenge recertified complete proposals by the final clock in eight auction and six hydraulic histories. Early gains exceeded fresh fitting by 8.49 and 4.06 points. The largest late decline outside the pure recodings was 3.09 points after the placement observation edit, within the registered tolerance. All four arms matched on stack objective in the fresh draws. In a separate replay of the eight earlier stack-objective draws, the prior rule's complete traces reproduced exactly. The direct payoff challenge restored fresh fitting's 64.96% mean gain there by recovering the missed 94.17% deployment in draw 2290805. That comparison used the original worlds and clocks after inspecting the prior result. Two executions reproduced all 24 forensic records, including 16 original signed traces. [Matched scientific traces](wide_transfer/observation-refit-challenge-arms.csv) · [Scored cells](wide_transfer/observation-refit-challenge-cells.csv) · [Forensic replay](wide_transfer/observation-refit-challenge-stack-replay.csv)

All four arms shared one raw assessment loss in aliased hydraulics. They recorded zero operating, paid and scope losses and refused both inadequate-protection conditions at zero spend. With zero raw losses among twelve exposed draws in each nominated recoding, the one-sided 95% conditional harm upper bound there was 22.09%. Both challenge rules passed the matched safety comparison. [Registered verdict](wide_transfer/observation-refit-challenge-verdict.json)

All fourteen workflow jobs succeeded. The thirteen draw archives reproduced 176 engineering and 2,112 scientific arm records byte for byte, including every service trace digest. The report reconstructed identically from the hosted and local sources. Select profile ranking as the primary frozen external learner and keep payoff ranking as a matched arm. Payoff ranking added 2.45 and 1.98 late points on this development cohort and had missed the preceding three-point gate in both fixed-law and live comparisons. [Verification](wide_transfer/observation-refit-challenge-verification.json)

## Check how much the short screen overstates the deployed difference

In the disclosed observation cells, replay each challenged rule and match its complete service trace to the signed output. Keep the 59 arm histories in which a post-edit transport proposal is active at the final checkpoint. Compare its six-reset nomination advantage with its independent final gain difference versus the matched fresh-fit arm. [Screen reconstruction](wide_transfer/observation_refit_screen_attribution.py)

| Observation cell | Active transported arm histories | Mean screen advantage | Mean independent gain difference |
| --- | ---: | ---: | ---: |
| Auctions | 17 | +16.92 points | +16.82 points |
| Hydraulics | 15 | +13.92 points | +13.54 points |
| Redundant placement | 14 | +34.15 points | −5.29 points |
| Stack balance | 12 | +70.59 points | +57.56 points |
| Microgrid dispatch | 1 | +6.96 points | +6.23 points |

Placement contributed all six active transport histories whose independently assessed gain fell below the fresh-fit arm. Its estimated advantage at nomination exceeded the independent service difference by 39.44 points on average. In auctions and hydraulics the mean differences were within 0.38 points. This comparison measures selected deployments and their matched fresh services, which can take different repair paths. Both reconstructions reproduced all 59 records with SHA-256 `db13ced5447ceb995cc05882e6cae7c7ddf3de3b9b539976b788806074fe1d8a`. [Matched screen and assessment values](wide_transfer/observation-refit-challenge-screen-attribution.csv)
