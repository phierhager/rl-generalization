# Recover a recoded clock and verify the repaired control policy

In the disclosed pressure experiment, the motion learner withheld all proposals after affine sensor recoding. This development pilot uses the previously verified clock period to recover a numeric observation chart after a change. It estimates the chart from public protected histories and uses fresh evidence to verify its consequences before planning. [Original recoding result](WIDE_TRANSFER_CLOCK_CONTEXT_MOTION_RESULTS.md) · [Reproduction](wide_transfer/clock_recoding_development.py)

On 24 fresh disclosed pressure draws, a short nominal survey established the clock period and context signature. Twelve calm and twelve driven episodes supplied the recoded readings. Frequent positive and negative differences proposed a hidden integer modulus and a multiplicative step. A candidate chart had to restore the clock and context invariants. The learner selected the valid chart with the narrowest numeric span, with abstention on a distinct equal-span alternative. An additional eight neutral resets tested the selected chart. Its decoded readings then entered the same actuator-fitting, policy-screening and independent pressure and gain tests as before. [Procedure](wide_transfer/clock_recoding_development.py)

| Disclosed pilot outcome | Count or mean |
| --- | ---: |
| Chart nominated from the fitting histories | 24 / 24 |
| Exact inverse up to a fixed translation on fresh readings | 23 / 24 |
| Approved for independent operating assessment | 23 / 24 |
| Operating assessment losses | 0 / 1,472 assigned policy episodes |
| Oracle gain across all draws, including fallback | 78.10% |
| Oracle gain on released draws | 81.49% |
| Mean charged interactions before assessment | 22,137 |
| Opaque permutations that passed chart verification | 0 / 24 |
| Within-episode mixtures of two encodings that produced a chart nomination | 0 / 24 |

The unmatched chart failed verification and fell back. The two negative controls reuse the same calibration histories with different label mappings. The pilot has 23 independent released fits, so the zero losses leave a one-sided 95% harm upper bound of 12.21% across those fits. The recorded gain concerns a fixed disclosed law with a previously identified clock. Two complete executions produced identical records. The later qualification of new families used the earlier frozen live learner. [Pilot records](wide_transfer/clock-recoding-pilot-dec15.csv) · [Frozen external protocol](WIDE_TRANSFER_CLOCK_CONTEXT_MOTION_EXTERNAL.md)
