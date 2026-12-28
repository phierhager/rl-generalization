# What repeated scouts miss on certified paths

Five protected transfer panels replayed changed-regime assessment paths and computed whether a fixed repeated-context scout could produce the same command sequence given the public observations. Pooling the audited first-active histories gives 1,849 of 3,088 paths with exactly zero probability under that scout, across 13 family and edit cells. Each cell contributes the first 16 active histories when available. Irregular order motifs contribute one because only one held-out draw readmitted. The gain column uses this active replay sample. Full-cell gain includes fallback whenever readmission failed. [Pooled replay counts](wide_transfer/live-path-support-comparison.csv)

| Environment and edit | Paths the repeated scout cannot produce | Gain on active sample | Full-cell final gain |
| --- | ---: | ---: | ---: |
| Perishable component dispatch, objective | 256/256 | 94.13% | 63.25% |
| Revocable priority reports, observation | 256/256 | 87.26% | 26.11% |
| Native tiny Hanabi, actions | 256/256 | 44.88% | 45.78% |
| Irreversible coalition ballots, objective | 256/256 | 18.09% | 18.88% |
| Irregular order motifs, observation | 16/16 | 10.26% | 0.01% |
| Irreversible budgeted chip firing, objective | 0/256 | 72.82% | 67.75% |

The same 100% unsupported-path rate coexists with full-cell gains from 0.01% to 63.25%. The replay also checks which zero-propensity paths can be produced by the learner's logged query bank. It accounts for all 256 dispatch paths and 206 of 256 priority-report paths, and zero of 256 in Hanabi. The two evidence sources answer different questions. The repeated scout defines one concrete displacement reference. The actual logged interventions reveal whether a particular learner acquired execution support for the displaced paths. Query-bank compatibility concerns the realized public history. A paired intervention is still needed to measure its return contribution. [Reproduction script](wide_transfer/live_path_support_comparison.py)
