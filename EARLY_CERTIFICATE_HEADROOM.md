# Early gain requires earlier recertification than the point estimates suggest

The live report uses an independent early clock drawn uniformly between 8,192 and 16,384 interactions after an edit, and tests gain with a one-sided bound across 512 draws. The timing requirement can be computed separately from policy discovery. In the delayed-motion fixed-law assay, discovery and admission used 16,758 interactions after a fresh start in the shear dynamics condition. [Fixed-law timing](WIDE_TRANSFER_DELAYED_MOTION_WITNESS_RESULTS.md) · [Live clocks](WIDE_TRANSFER_RANDOMIZED_MOTION_LIVE_PROTOCOL.md)

To give timing its most favorable outcome, assign every draw its maximum plausible stale gain until recertification and its maximum plausible fresh gain after recertification. The registered lower bound is coordinate-wise monotone in the offered gains, so these optimistic outcomes upper-bound what each realized count of early recertifications can certify. Find the smallest count that could clear the gain gate. If all recertifications take the same elapsed time, the count follows a binomial law under the independent early clocks. Inverting its tail gives the latest completion time with a 90% chance of clearing the gain gate under the stated ceilings.

| Stale gain ceiling | Fresh gain ceiling | Gain target | Minimum early recertifications / 512 | Latest common completion time for 90% pass probability |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 95% | 80% | 467 | 8,797 |
| 0% | 94% | 80% | 471 | 8,738 |
| 0% | 90% | 80% | 487 | 8,509 |
| 40% | 95% | 80% | 424 | 9,440 |
| 70% | 95% | 80% | 303 | 11,318 |
| 0% | 95% | 90% | 511 | 8,200 |
| 0% | 94% | 90% | Unattainable at this gain ceiling | Unattainable |

When an edit invalidates the old controller, the registered evidence needs nearly all draws to regain useful service early. Keeping a safe, partly useful policy changes the timing budget. The calculation separates delays in detecting the edit, obtaining decision-relevant evidence and recertifying whole-policy outcomes from losses in the quality of the newly offered controller. It concerns the stated gain bounds. Harm, scope and alarm gates still have their own evidence requirements. [Exact bounds across 24 scenarios](wide_transfer/early-certificate-headroom.csv) · [Reproduction](wide_transfer/early_certificate_headroom.py)
