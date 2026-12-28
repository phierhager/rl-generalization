# When one delay cannot explain a switched readout

In the registered latch process, randomized independent commands drive a four-state register. The ordinary reading reports the two-step-old register and the current target. Under the observation edit, the register is two steps old for target one and four steps old for target zero. The target stays public. This diagnostic was calculated from the task definition before collecting registered learner outcomes. [Registered task](WIDE_TRANSFER_PROTECTED_EXCITATION_EXTERNAL.md)

Enumerate the exact stationary joint distribution of the current reading, a candidate earlier command and the next reading. For each candidate delay, compute its best possible one-step log score and its modal accuracy. Combine the two target values before selecting a single delay. The conditional control uses the public target to select a delay before prediction.

| Readout | Best global delay | Log-score lead over the second delay | Global modal accuracy | Target-conditioned modal accuracy |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 2 | 0.71149 | 99.51% | 99.51% |
| Observation edit | 2 | 0.00020 | 80.17% | 99.51% |

The edited process preserves local predictability in each target context and loses the separation between global delay candidates. Its best global accuracy meets the frozen 60% screen, while its population log-score margin falls below the required 0.05. The mechanistic forecast is that the global delay screen becomes less reliable after recoding. Short data sets can favor a context that happened to be sampled more often, so the population calculation leaves room for finite-sample nominations. The conditional predictor is an analytical comparison. The deployed learner remains the frozen global-delay learner. [Calculation](wide_transfer/delayed_latch_identifiability.py) · [Exact scores](wide_transfer/delayed-latch-identifiability.csv)
