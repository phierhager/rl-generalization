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

## Verify the chart from shorter protected prefixes

Suppose an archived reading has clock phase $x_t \equiv t+\theta\pmod p$. Under the correct candidate multiplicative inverse modulo $M$, the decoded reading before choosing its origin equals $z_t=(x_t+b)\bmod M$ for some unknown shift $b$. The residue $z_t-t\pmod p$ takes at most two values. If both occur, the lower numeric readings come from the wrapped region, and the residue of the upper group exceeds the lower residue by $M\pmod p$. A candidate origin between the two ordered groups therefore restores the phase across the observed histories. When $M$ is a multiple of $p$, the phase alone cannot locate the origin. The context and action-response checks provide further constraints. [Chart construction](wide_transfer/clock_recoding_development.py)

Run a paired calibration pilot on 32 fresh disclosed pressure traces with synthetic affine recodings at four distinct moduli. Use a new scale and offset per draw, and an independent verification stream. Twenty-four calibration trials either continued to the full horizon or took authenticated retreat after four learned clock cycles. Every short history matched the corresponding prefix of its paired full history. Both arms recovered equivalent charts on all 32 verification streams. The short arm used 1,680 charged interactions for calibration, compared with 3,288 for the full arm. The independent verification used 1,096 interactions per draw. This 48.9% saving measures chart discovery on the disclosed plant. Both executions reproduced all 64 records byte for byte. [Prefix pilot](wide_transfer/clock_recoding_prefix_development.py) · [Paired records](wide_transfer/clock-recoding-prefix-pilot-dec15.csv)

## Reuse calibration traces after a live observation change

On twelve fresh disclosed draws with an unannounced observation recoding, compare the frozen live portfolio, a decoder that collects a fresh full motion survey, and a decoder that refits from its short calibration traces before screening the contextual targets. Both decoder arms retain the independent directed pressure test and whole-policy admission. [Disclosed live pilot](wide_transfer/clock_recoding_live_development.py)

| Arm | Mean early gain | Mean final gain | Decoder recertifications | Median edit-to-approval time |
| --- | ---: | ---: | ---: | ---: |
| Frozen live portfolio | 0.00% | 7.91% | 0 / 12 | — |
| Full rediscovery | 0.00% | 76.32% | 11 / 12 | 25,436 interactions |
| Short-trace reuse | 0.00% | 76.02% | 11 / 12 | 15,572 interactions |

Among the decoder recertifications, median fitting charge fell from 17,730 to 7,866 interactions. Reusing the measured histories moved recertification 9,864 interactions earlier at the median. The live evidence still arrived after the early checkpoint on every draw. All three arms recorded zero raw or paid operating losses and zero scope failures. [Paired live outcomes](wide_transfer/clock-recoding-live-pilot-dec15.csv)
