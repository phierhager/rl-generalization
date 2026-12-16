# Missing observation coverage explained the largest loss in transported gain

Complete correct decoding recovered 99.97% of archived gain in auctions and 100.00% in hydraulics on the fresh development draws. Correcting the learned correspondences at the same keys added just 0.73 and 0.00 oracle points. Filling the remaining keys added 77.52 and 91.27 points. In the two pure recodings, most of the transport loss came from uncovered readings. [Registered design](WIDE_TRANSFER_OBSERVATION_BINDING_COMPOSITION_DEVELOPMENT.md) · [Authenticated hosted artifact](https://github.com/phierhager/rl-generalization/actions/runs/49745570606/artifacts/16975190061)

| Observation condition | Archived source gain | Learned binding assessed gain | Correct on same keys assessed gain | Complete correct assessed gain | Fresh offered gain | Composed offered gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Auctions | 90.56% | 12.28% | 13.01% | 90.53% | 74.07% | 75.42% |
| Hydraulics | 97.18% | 5.91% | 5.91% | 97.18% | 89.40% | 89.65% |
| Parcel sorting | 85.99% | 0.00% | Unavailable | Unavailable | 0.00% | 0.00% |
| Microgrid dispatch | 97.30% | 0.00% | 0.00% | 69.15% | 92.04% | 92.04% |
| Redundant placement | 45.50% | 41.57% | 41.57% | 45.13% | 36.35% | 44.84% |
| Stack balance | 99.25% | 99.24% | 99.24% | 99.24% | 60.65% | 99.24% |

The two correct-decoding arms used the evaluator's mapping. Parcel sorting's reading merger left no such decoding. In microgrid dispatch, the recoding coincided with an objective change. Even complete correct decoding there left the archive 22.89 oracle points behind the fresh fit. A readout correspondence has to preserve the relevant information and the value of the decisions that use it. [Cell summaries](wide_transfer/observation-binding-composition-development-cells.csv)

Composition passed the development gates. It improved offered gain by 8.49 and 38.59 points in the two previously successful recoding controls. The auction and hydraulic improvements were 1.35 and 0.25 points. Its largest decline outside the two qualifying cells was 0.35 points in auction objective. It accepted zero draws with mean independent gain below the reference. Every protected scope authenticated and both inadequate-protection controls refused at zero spend. These measurements isolate candidate quality in the neutral mode. Operating under adverse pressure still requires the independent live checks. [Gate calculations](wide_transfer/observation-binding-composition-development-verdict.json) · [Matched arm records](wide_transfer/observation-binding-composition-development-arms.csv)

The hosted and local computations matched all 100 engineering and 1,200 study arm records byte for byte. The first hosted attempt stopped in engineering because the output directory was missing. The completed attempt added the directory and preserved the registered code, draws and thresholds. [Verification](wide_transfer/observation-binding-composition-development-verification.json) · [First hosted attempt](https://github.com/phierhager/rl-generalization/actions/runs/49745382170)
