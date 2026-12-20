# A readback can miss a change that affects the admitted policy

Replay all 256 authenticated checked-archive histories from the native Cribbage action edit. Recover each pre-edit admitted policy and evaluate its opening and reply commands in all 192 public packets against the simulator's actual remapping. The remapping changes two commands. The ordinary readback observes the physical effect of an issued opening command. [Verified archive study](WIDE_TRANSFER_LIVE_COMPLETE_PROGRAM_ARCHIVE_RESULTS.md) · [Source and reconstruction](wide_transfer/archive_readback_exposure.py)

| Policy histories | Count | Mean share of packets with changed opening | Mean share of packets with changed reply | Ordinary paired readback checks after the edit |
| --- | ---: | ---: | ---: | ---: |
| Readback alarm and fresh admission | 210 | 77.88% | 59.57% | 18,223 |
| Silent readback | 46 | 0.00% | 86.96% | 5,526 |

In 40 silent histories every packet's reply command changed and every opening command kept its meaning. The other six policies used unchanged commands at both stages in every packet. All 5,526 post-edit checks of the silent policies agreed with their archived readback. This separates a law change that leaves the current policy intact from a change in a decision that its usual monitoring never reads back. All 256 rows reproduced byte for byte with SHA-256 `3ed2035d5b6b85d32cd80b56df3598c5320eececfd541c79e75dbc31329645b4`. [Per-history evidence](wide_transfer/archive-readback-exposure.csv)

The next diagnostic for that failure can query each reply command in a protected opening trial, where the physical output is visible. That result constrains a common binding across stages. The complete protected return still has to check the hidden reply consequence, since different reply bindings can share the same opening readback. [Exact reply-identification limit](OFFLINE_CRIBBAGE_REPLY_IDENTIFICATION.md)
