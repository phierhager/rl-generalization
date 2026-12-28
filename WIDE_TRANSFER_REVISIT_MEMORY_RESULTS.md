# Additional revisit clocks exposed interlock reward and diluted binary relay discovery

All 74 jobs passed. Independent verification authenticated 72 source archives and 9,216 paired draws. All 18 engineering histories, 36 scientific replays, and three hosted report files matched byte for byte. The report SHA-256 is `e4601d2d9530c3d25e641f3f56ca359240e49479c0bef98725f951f3e7a7606c`. [Registration](WIDE_TRANSFER_REVISIT_MEMORY.md) · [Hosted report](https://github.com/phierhager/rl-generalization/actions/runs/49152155965/artifacts/16692805013) · [Signed sources](wide_transfer/revisit-memory-signed-sources.csv) · [Independent replays](wide_transfer/revisit-memory-independent-replays.csv)

| Family and law | Parity hit rate | Mixed hit rate | Distinct-cycle hit rate | Distinct lower lift over parity |
| --- | ---: | ---: | ---: | ---: |
| Ternary interlock, stationary | 0% | 17.77% | 38.28% | 29.74 points |
| Ternary interlock, changed delay | 0% | 15.82% | 40.04% | 31.38 points |
| Binary relay, stationary | 100% | 98.63% | 98.24% | −5.23 points |
| Binary relay, changed delay | 100% | 98.05% | 97.46% | −6.48 points |
| Irreversible ledger, stationary | 90.23% | 90.04% | 89.84% | −3.11 points |
| Irreversible ledger, remapped commands | 90.43% | 90.43% | 90.43% | −2.43 points |
| Coupled reservoir, stationary and new objective | 100% | 100% | 100% | −2.22 points |

The interlock passed the registered 20-point lift over parity in both laws. In the distinct-cycle arm, three-phase assignments produced 230 of 242 positive stationary returns and 238 of 249 positive returns after the delay edit. The separate ten-point lower lift over mixed independent assignment failed in stationarity (9.26 points) and passed after the delay edit (12.66 points). Preservation failed in both binary relay laws, where the mixed schedules spent fewer of their resets on parity. The reservoir and ledger passed preservation. Zero scope failures occurred in all scored arms. All 3,072 unprotected draws across the two controls and three arms refused before spending an interaction. [Cells](wide_transfer/revisit-memory-cells.csv) · [Registered verdict](wide_transfer/revisit-memory-verdict.json)

Distinct cycles acquired terminal evidence in roughly two in five interlock fits. No candidate was selected or released in this study. The ledger's roughly 90% discovery rate under these assignments shows that a logger can find payoff in that family even though the earlier frozen qualification never produced positive independently admitted gain. The two protocols used different assignments and cohorts. The evidence motivates checking how often an above-reference trajectory can be converted into a transferable controller under unchanged independent admission.
