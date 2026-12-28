# Terminal return credit from checked numeric readouts

Four disclosed processes compare two policies fitted to the same 72 uniformly randomized protected episodes. Both receive the observations, commands and terminal return. The categorical policy fits its existing history features. The factored policy uses paired pulse checks to isolate digits that retain recent actions, then fits terminal credit to the remaining numeric axes and the recovered action digits. A third policy with the same factored representation uses evaluator-only witness action labels to measure how much headroom remains. Each policy is assessed on 24 fresh protected resets for each of eight matched draws. [Fitting and assessment](wide_transfer/causal_readout_return_development.py) · [Paired readout checks](WIDE_TRANSFER_COMMAND_READOUT_EVIDENCE.md)

| Process and law | Categorical terminal credit | Factored terminal credit | Factored witness labels |
| --- | ---: | ---: | ---: |
| Conveyor, stationary | 43.59% | 80.89% | 93.57% |
| Conveyor, dynamics | 34.16% | 71.00% | 92.05% |
| Conveyor, observation | 43.59% | 43.59% | 43.59% |
| Optical trap, stationary | 11.74% | 78.14% | 86.45% |
| Optical trap, dynamics | 13.25% | 78.95% | 84.98% |
| Optical trap, observation | 11.74% | 11.74% | 11.74% |
| Fermenter, stationary | 73.68% | 82.59% | 97.87% |
| Fermenter, dynamics | 69.96% | 82.48% | 85.74% |
| Fermenter, observation | 73.68% | 82.80% | 97.87% |
| First passage, stationary / dynamics / observation | 47.33% / 35.87% / 47.33% | 47.33% / 35.87% / 47.33% | 47.33% / 35.87% / 47.33% |

Entries are mean fractions of the evaluator's oracle improvement envelope. Factored terminal credit won 49, lost 7 and tied 40 of the 96 within-draw comparisons. The modular conveyor and optical recodes and all first-passage cases reverted to the categorical policy because the checks could not isolate a field. All assessed protected payoffs met the raw return floor. The matched pulse checks use authenticated simulator prefixes and their paired randomness. [Complete matched records](wide_transfer/causal-readout-return-engineering.csv)

## Fitting budget and unseen requests

The same 72 fitting resets were truncated to the first 24, 48 and 72. Every policy was independently assessed using the same 24 evaluation resets per matched draw. Counts of unseen requests use exact public reading and command pairs from the finite fit prefix. The uniform logger gives each legal fitting command positive probability. [Complete budget records](wide_transfer/causal-readout-return-budget-engineering.csv)

| Process and law | Oracle improvement at 24 / 48 / 72 | Unseen requests at 24 / 48 / 72 | Median protected interactions through fit at 24 / 48 / 72 |
| --- | --- | --- | --- |
| Conveyor, dynamics | 55.16% / 64.73% / 71.00% | 83.48% / 68.20% / 57.59% | 5,732 / 8,876 / 12,020 |
| Optical trap, dynamics | 62.72% / 72.62% / 78.95% | 82.67% / 67.68% / 60.26% | 4,588 / 7,204 / 9,820 |
| Fermenter, observation | 66.48% / 76.00% / 82.80% | 0.03% / 0% / 0% | 4,088 / 6,416 / 8,744 |

All 192 assessed conveyor paths and all 192 assessed optical paths per fitting budget included an unseen request in the tabled laws. The interaction charges include field discovery and paired confirmation. Assessment adds a median 3,144, 2,616 and 2,328 interactions respectively. The budget sweep covers 864 records and the 72-reset comparison covers 288. Each reproduced byte for byte, with SHA-256 `4764797bdd9650ddcef2d50c8aee1c64b3a0abb785521380328c57a03b821fdc` and `f52cf7e88ebe0d0838020dd291a8ec6cc5c3f3186baf119796eebb88dc378263` respectively.

These protected engineering comparisons support using recovered coordinates to credit unfamiliar reading-command requests from terminal returns. They leave open whether the method can acquire its coordinates on ordinary resets, afford the fitting budget before the registered recovery deadline and certify its proposed policy for release.
