# Measure support in the representation that the repaired policy actually uses

Replay the authenticated fixed-law observation comparisons and count each assessed non-reference command against the 72 archived trajectories. Count raw reading–command pairs, then apply the fitted observation binding and count archived reading–command support again. Count exact elapsed decision age separately. The diagnostic reproduces the previously verified return, fitting, screening and repair outcomes before using any trace. [Fixed-law binding results](WIDE_TRANSFER_CHECKED_OBSERVATION_BINDING_RESULTS.md) · [Reproduction](wide_transfer/observation_binding_support_attribution.py)

| Repaired observation policy | Unseen raw pairs | Unseen after binding | Unseen after binding at exact age | Offered oracle gain |
| --- | ---: | ---: | ---: | ---: |
| Material tempering | 22.57% | 0% | 0.96% | 83.79% |
| Redundant placement | 11.81% | 0% | 0.61% | 58.81% |
| Stack balance | 28.85% | 0% | 0.93% | 99.27% |
| Two-view tomography | 87.14% | 0% | 0% | 8.25% |

All assessed non-reference moves from the three successful bound policies used pairs present in the archived representation. Large apparent departures under raw readings vanished after restoring observation correspondences. In tomography, even complete archived pair support left little usable gain after sensor merging. This measurement separates support recovery under a new readout from identifying the value of an unobserved counterfactual decision. Both independent executions produced the same 144 records with SHA-256 `af9489a83633ad860c808b9daf1fdbccb652081d2b00907d582b631a832bacbe`. [All replayed support records](wide_transfer/observation-binding-support-attribution.csv)

## Full-trajectory support

The archived logger draws one command per current and previous reading pair and repeats it on every later visit within that episode. A pure relabeling preserves equality of these reading pairs. A trajectory that requests two different commands at the same pair has zero propensity under that logger. On a consistent trajectory with $k$ distinct pairs and four available commands, its action propensity is $4^{-k}$. [Repeated logger](wide_transfer/repeated_history_assignment_development.py)

| Bound policy after a pure recoding | Paths with zero logging propensity | Gain from these paths, averaged over all assessed paths | Total assessed oracle gain |
| --- | ---: | ---: | ---: |
| Material tempering | 1,013 / 1,152 | 73.18% | 83.79% |
| Redundant placement | 990 / 1,152 | 51.29% | 58.81% |
| Stack balance | 1,092 / 1,152 | 94.10% | 99.27% |

No early retreat contributed to these zero counts. The repaired policies reused locally supported choices in complete command sequences that the archive logger could not generate. Their gains were measured on independent protected episodes from the edited world. Both replays reproduced the 72 full-path support rows byte for byte, with SHA-256 `1b84fec808b3f21ad6efc91436c1733dfac465c225134dda56a32be061dc8809`. [Complete-path support and returns](wide_transfer/observation-binding-path-support.csv)
