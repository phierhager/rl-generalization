# Diagnose which near-oracle gap comes from terminal credit

Fit the same protected episodes with either the current numeric representation or that representation plus two exponentially weighted history traces and a memory of intermittently reported coordinate values. For each representation, compare a policy fitted only to observed terminal returns with a diagnostic fitted to public-information witness action labels. The labels are evaluator inputs for the diagnostic arm. The return arm uses the same conditional action covariance in both representations. Assess every fitted policy on new protected resets. [Attribution implementation](wide_transfer/readout_memory_credit_attribution.py)

| Disclosed law, 72 fitting resets | Terminal credit | Terminal plus memory | Witness labels | Witness labels plus memory |
| --- | ---: | ---: | ---: | ---: |
| Buoyancy stationary | 49.64% | 49.21% | 66.54% | 63.89% |
| Buoyancy dynamics | 54.89% | 55.02% | 82.69% | 82.94% |
| Buoyancy objective | 47.82% | 48.22% | 66.88% | 63.80% |
| Conveyor dynamics | 70.92% | 70.74% | 90.69% | 90.86% |
| Optical-trap dynamics | 67.68% | 64.85% | 86.91% | 86.89% |
| Fermenter observations | 79.86% | 80.17% | 98.48% | 98.48% |

No 72-reset terminal-credit condition gained more than half an oracle point from the added memory. Witness labels recovered a 27.80-point gap in buoyancy dynamics and a 19.06-point gap in buoyancy objective with the current representation. In the latter law the same representation and label fitting still fell below 67%, pointing to a second limit in the decision features or policy fit. Fermenter observation recoding reached 98.48% with labels and 79.86% from terminal credit. This comparison identifies headroom in the specified supervised diagnostic and supports measuring representation and credit separately. All 384 records reproduced byte for byte with SHA-256 `9707c096072d86d8ba771e02860ef90298b35355012d30ac41f95522f7513bd0`. [Matched records](wide_transfer/readout-memory-credit-attribution.csv)
