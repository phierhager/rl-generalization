# Complete binding improved two live recodings and missed preservation

The checked payoff rule reached 87.53% of oracle gain in auctions and 90.25% in hydraulics at both late clocks. Its lift over the stronger control was 9.73 and 5.22 points, with full proposals recertified in five and six of eight draws. The checked profile rule qualified on the auction gain gate and came 0.55 points short of the hydraulic lift threshold. Payoff ranking missed its separate three-point gate against the profile rule. [Registered live comparison](WIDE_TRANSFER_OBSERVATION_PAYOFF_BINDING_LIVE_DEVELOPMENT.md) · [Authenticated report](https://github.com/phierhager/rl-generalization/actions/runs/49748905945/artifacts/16975821727)

| Condition | Fresh fit final gain | Partial composition final gain | Checked profile final gain | Checked payoff final gain | Checked payoff early gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Auctions, pure recoding | 73.20% | 77.79% | 85.28% | 87.53% | 34.31% |
| Hydraulics, pure recoding | 84.65% | 85.03% | 89.48% | 90.25% | 22.05% |
| Parcel sorting, information loss | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Microgrid, readout and objective edit | 84.60% | 84.60% | 84.60% | 84.60% | 0.00% |
| Stack balance, objective edit | 64.96% | 53.18% | 53.18% | 53.18% | 22.91% |

Both complete-proposal arms fell through to partial composition in stack objective. Neither produced a complete bank there. The resulting 11.77-point late shortfall against fresh fitting failed preservation and prevents external promotion under the registered rule. Auction early gain improved by 5.28 points over both controls in the checked payoff arm. The hydraulic early improvement was below one point. [All scored cells](wide_transfer/observation-payoff-binding-live-cells.csv) · [Gate decisions](wide_transfer/observation-payoff-binding-live-verdict.json)

No arm recorded an operating, assessment, paid or scope loss, and both inadequate-protection controls refused every draw at zero spend. Zero losses in eight exposed draws leaves a one-sided 95% conditional harm upper bound of 31.23% in the two nominated observation cells. Both safety comparison gates passed under the disclosed development protocol. [Matched outcomes and trace digests](wide_transfer/observation-payoff-binding-live-arms.csv)

All ten hosted jobs succeeded. Every one of the nine draw archives matched its independent execution, covering 176 engineering and 1,408 scientific arm records with full service trace digests. The three report files rebuilt byte for byte from both sets of draws. [Verification](wide_transfer/observation-payoff-binding-live-verification.json)
