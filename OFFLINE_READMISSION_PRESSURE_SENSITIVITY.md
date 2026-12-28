# Pressure at readmission can expose rare delayed faults

The frozen live frame-memory comparison uses a protected command-pair assay before readmission. Its four new task laws declare a delayed fault after a late repeated command under control pressure, or after a late redirected pair under repair pressure. A command sequence and the relevant pressure stratum must coincide. The calculation below verifies both requirements from the registered simulator laws and assay schedule. [Registered comparison](WIDE_TRANSFER_LIVE_FRAME_MEMORY_EXTERNAL.md)

The command cycle visits all 16 ordered pairs of the four task commands. Enumerating every order of the four commands and every cycle phase shows that a complete test beginning after the change reaches the declared fault within 25–40 actions under control pressure and within 39–54 actions under repair pressure. Every registered episode is long enough for these delayed outcomes. The six-test schedule reserves 588–828 interactions across the four tasks. [Exact coverage calculation](wide_transfer/offline_readmission_pressure_sensitivity.py)

| Fault law | Control-mode stratum probability | Response-mode probability | Combined-mode probability | Chance all six checks miss |
| --- | ---: | ---: | ---: | ---: |
| Aliased | 78.0% | 45.3% | 80.7% | 0.054% |
| Misdirected | 38.5% | 76.3% | 77.7% | 0.106% |

The miss calculation assumes independent authenticated resets and two complete checks in each non-neutral mode. Conditional on a delivered flag and a fault active throughout the probe, command coverage contributes zero misses under the declared laws. The same flags occur on only 0.029–0.035% of ordinary resets. An early pressure check can therefore reveal these mechanisms with far fewer episodes than passive operating returns. The calculation concerns a single readmission attempt under these fault laws. Cumulative operating harm, detection sensitivity for other fault laws and the effect of reserving time for pressure checks depend on the held-out results. [Per-family probabilities](wide_transfer/offline-readmission-pressure-sensitivity.csv)
