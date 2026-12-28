# How much information is in a matched action pulse?

Consider two equally likely additive command effects, zero and one. Public noise is uniform on the integers from zero through `L - 1`. A control command returns only the noise, while a treated command adds the unknown effect. The noise law and its support are known in this calculation. An independent treated reading can distinguish the two effects only at an endpoint, which has probability `1/L` under either law. With `n` independent resets, optimal error is `0.5 * (1 - 1/L)^n` if all are treated and `0.5 * (1 - 1/(2L))^n` if each assignment is independently balanced.

A paired probe samples treated and control actions with the same noise draw with probability `rho` and independent draws otherwise. These pairs are independent of each other. In the overlapping support, each pair either votes for one effect through a matching one-unit or zero difference, or leaves the likelihood ratio unchanged. The program propagates the distribution of that signed vote count, removes endpoints whose effects are identified exactly, and computes minimum classification risk with a fair tie break. Independent enumeration checks the risk for one and two pairs over two smaller noise supports. [Exact calculation](wide_transfer/offline_pulse_pair_information.py)

| Noise width | Shared draw probability | Randomized independent resets | All-treated independent resets | Paired resets |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 5% | 73 | 36 | 54 |
| 64 | 5% | 294 | 147 | 96 |
| 256 | 5% | 1,178 | 589 | 98 |
| 256 | 10% | 1,178 | 589 | 46 |
| 256 | 50% | 1,178 | 589 | 8 |
| 256 | 100% | 1,178 | 589 | 2 |
| 1,024 | 5% | 4,715 | 2,357 | 92 |

Each entry is the first reset count whose Bayes error is at most 5%. The pairing advantage depends on nuisance width and authenticated dependence. Equality of public prefix histories alone leaves the coupling between hidden states undetermined. The 5% threshold concerns effect classification under the specified toy law. Deployment harm remains a distinct estimand. All 16 records reproduced byte for byte with SHA-256 `ca5502140efa6cc64e716aec2fcdfc74cb349831ef2e1db6610491226e4b8f05`. [Complete exact results](wide_transfer/offline-pulse-pair-information.csv)
