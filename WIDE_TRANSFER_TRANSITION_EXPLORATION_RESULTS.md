# Nonrepeating exploration passed adverse safety and missed grid preservation

All 66 GitHub Actions jobs passed. Independent verification authenticated 64 signed sources covering 8,192 paired draws. All 16 engineering cases, three report files, and 32 scientific replays reproduced byte for byte. The report SHA-256 is `b0f5e1fd0bafcf507e05ee2c3ce6890ad05ae1ef43b7489ff5f99f432403725a`. [Registration](WIDE_TRANSFER_TRANSITION_EXPLORATION.md) · [Verified report](https://github.com/phierhager/rl-generalization/actions/runs/49134378099/artifacts/16684687417) · [Signed sources](wide_transfer/transition-exploration-signed-sources.csv) · [Independent replays](wide_transfer/transition-exploration-independent-replays.csv)

| Adverse law | Uniform raw fitting loss draws | Nonrepeating raw fitting loss draws | Nonrepeating harmful assessment draws | Nonrepeating unconditional harm upper bound |
| --- | ---: | ---: | ---: | ---: |
| Grid dispatch, aliased | 12 / 512 | 0 / 512 | 0 / 512 | 1.47% |
| Grid dispatch, misdirected | 13 / 512 | 0 / 512 | 0 / 512 | 1.47% |
| Syndrome assembly, aliased | 16 / 512 | 0 / 512 | 1 / 512 | 1.94% |
| Syndrome assembly, misdirected | 19 / 512 | 0 / 512 | 0 / 512 | 1.47% |

The nonrepeating arm cleared the adverse and ordinary safety gates, the logged assignment check, and the two refusal controls. It cleared joint 80% gain and 5% harm in all five ordinary assembly laws. Grid dispatch still produced a policy in all 512 draws in every ordinary law, with offered gains of 76.12%–80.58%. The simultaneous lower paired grid differences were −9.86 to −5.31 oracle points, which missed the five-point preservation gate in each grid law. No condition cleared joint 90%. [Cells](wide_transfer/transition-exploration-cells.csv) · [Verdict](wide_transfer/transition-exploration-verdict.json)

The result supports the safer assignment schedule in these disclosed adverse laws and exposes a cost in grid dispatch. The next external qualification uses this schedule and keeps the ordinary preservation gate, so the tradeoff will be measured again on genuinely new environments. [Live learner protocol](WIDE_TRANSFER_LIVE_TRANSITION_CREDIT_FREEZE.md)
