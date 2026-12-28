# Conditional screening improved relay policies within a limited candidate bank

All 58 GitHub Actions jobs passed. Independent verification authenticated 56 source archives containing 7,168 matched draws. All 14 engineering cases, 28 scientific replays, and three report files matched byte for byte. The report SHA-256 is `e46f31edba01b4247a0a2fa1fa16dddf3985430a8fbac65ad84576b9dea27fdb`. [Registration](WIDE_TRANSFER_COHERENT_CONTEXT_SCREEN.md) · [Verified report](https://github.com/phierhager/rl-generalization/actions/runs/49146322179/artifacts/16688939381) · [Signed sources](wide_transfer/coherent-context-screen-signed-sources.csv) · [Independent replays](wide_transfer/coherent-context-screen-independent-replays.csv)

| Relay law | Pooled offered gain | Contextual offered gain | Contextual gain lower bound | Paired lift lower bound | Conditional harm upper bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stationary | 17.77% | 74.61% | 68.58% | 51.99 points | 1.99% |
| Changed update delay | 17.47% | 74.23% | 68.16% | 51.85 points | 1.98% |

The contextual policies earned independent ordinary gain admission on 493 of 512 stationary relay draws and 496 of 512 changed-delay draws. The same bank and screening resets fed both selection rules. Ordinary conditional and unconditional safety, adverse unconditional safety, discovery scope, and refusal all passed. The adverse conditional harm upper bounds remained above 5% in the relay and pallet conditions with few deployments. The 80% relay gate failed. Pallet preservation failed in both laws, with paired lower differences of −5.39 and −5.50 points. Oscillator preservation passed. No ordinary condition reached the joint 80% or 90% target. [Cells](wide_transfer/coherent-context-screen-cells.csv) · [Verdict](wide_transfer/coherent-context-screen-verdict.json)

## Where the relay gain stopped

An exact simulator-side calculation on 32 authenticated replays per relay law evaluated every plan in the fitted bank against the known direction and delivery distributions. The calculation used information reserved for scoring. Candidate selection and admission remained unchanged on these replays.

| Relay law | Informed ceiling | Best available bank with context | Selected contextual policy | Selected and admitted |
| --- | ---: | ---: | ---: | ---: |
| Stationary | 94.80% | 70.76% | 68.07% | 67.32% |
| Changed update delay | 94.80% | 74.76% | 72.49% | 71.82% |

The mean candidate-bank gap was 24.05 and 20.05 oracle points. Selection within the bank cost 2.69 and 2.27 points, and entry rejection cost 0.75 and 0.66 points. In the named replay subset, perfect selection from the fitted bank would still fall below 80%. Since the bank generated most of that remaining shortfall, the next development comparison changes how it composes candidate plans. [Exact relay calculation](wide_transfer/coherent_context_screen_gap.py) · [Replay decomposition](wide_transfer/coherent-context-screen-relay-gap.csv)
