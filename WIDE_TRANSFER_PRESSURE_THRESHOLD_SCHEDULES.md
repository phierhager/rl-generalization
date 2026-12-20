# Pressure costs depend on which miss probability the schedule must preserve

For the previously disclosed three-stratum pressure interface, 42 protected resets preserve the old 48-reset schedule's worst-case miss probability at mean stratum harm of 5%. The schedule uses 15, 20 and 7 resets in the three pressure modes. Its worst-case miss probability is at most 13.24%, compared with 13.40% under the old allocation. Requiring a five-percent miss probability at the same mean harm threshold instead takes 63 resets with an allocation of 22, 29 and 12. [Schedule and bound table](wide_transfer/pressure-threshold-schedules.csv) · [Existing pressure interface](FINITE_PRESSURE_AUDIT_DOMINANCE.md)

| Adverse alternative | Baseline worst miss at the threshold | Minimum protected resets preserving baseline worst miss |
| --- | ---: | ---: |
| At least one stratum with 5% harm | 51.80% | 42 |
| Mean stratum harm of 5% | 13.40% | 42 |
| Mean stratum harm of 10% | 1.60% | 42 |
| Mean stratum harm of 20% | 0.01470% | 43 |

For a proposed reset allocation, the chance of observing zero losses is the product of its mode-specific zero-loss probabilities. Each mode has the declared mixture of harmful strata. For a one-stratum alternative, the least detectable harm occurs on an axis at the severity threshold. For the mean alternative, the program minimizes the convex negative log miss probability over a simplex. A supporting hyperplane bounds the minimum from below, and a feasible adverse mixture supplies the upper bound. Integer allocations below the reported budget fail at least one feasible adverse mixture. The primal and supporting bounds agreed to within $10^{-6}$ in the calculations. [Optimization and verification code](wide_transfer/pressure_threshold_schedules.py)

The earlier 48-reset lower bound preserves sensitivity pointwise down to arbitrarily small harm in each stratum. The new calculation asks for preservation of the worst miss probability over an explicitly specified alternative region. Choosing the region and miss limit determines the audit cost. The numbers concern independent protected resets under the declared mixture. Live deployment and adverse withdrawal are separate outcomes in the registered studies. [Fresh-repair timing evidence](WIDE_TRANSFER_REPAIR_DEADLINE_DECOMPOSITION.md)
