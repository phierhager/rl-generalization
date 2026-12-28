# Discovered state support recovered near-oracle protected phase gain

The discovered-state guard passed all registered gates on 1,024 fresh matched draws. It recovered 96.71% and 98.39% of oracle improvement in phase observation recoding and phase dynamics, respectively, with simultaneous gain lower bounds above 90% in both. It reused action evidence at previously unseen reading–action pairs on more than 10% of decisions in both phase laws. [Registration](WIDE_TRANSFER_LOCAL_SCOPE_CHECKED_STATE.md) · [Authenticated hosted report](https://github.com/phierhager/rl-generalization/actions/runs/50572746836/artifacts/17344301487)

| Protected law | Action-history gain | Learned state with raw guard | Learned state with state guard | Paired lower lift over raw guard | Decisions at unseen reading–action pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase observation | 43.35% | 78.44% | 96.71% | +14.41 points | 10.66% |
| Phase dynamics | 41.82% | 79.62% | 98.39% | +14.91 points | 10.59% |
| Packet observation | 61.89% | 61.89% | 61.89% | −3.26 points | 1.61% |
| Thermoelastic dynamics | 76.00% | 76.00% | 76.00% | −3.26 points | 1.43% |

Both phase laws identified a state in all 256 draws. The raw and state guards used the same learned state and terminal payoff fit. Testing recurrence at the inferred decision direction increased gain by 18.27 and 18.78 points over testing for a familiar raw reading. The simultaneous lower bounds on state-guard gain were 93.50% and 95.17%. The lower bounds on unseen-pair decisions were 10.29% and 10.22%. None of the protected phase assessments latched on a contradiction. Each phase fit used 96 protected resets and 12,576 interactions, with separate assessment streams. [Registered cells](wide_transfer/local-scope-checked-state-cells.csv)

In packet and thermoelastic control, discovery declined every draw and kept the action-history controller. The simultaneous upper bound on admission in each comparison was 3.26%. The result establishes selective recovery within the protected phase mechanism across two laws. The existing first-visit calculation gives a separate bound for harmful raw effects outside the discovered model. A new live offer requires independent checks of gain and harm through arbitrary-time changes. [Frozen verdict](wide_transfer/local-scope-checked-state-verdict.json) · [Scope and first-visit risk](OFFLINE_CHECKED_CYCLIC_READOUT.md)

All 34 Actions jobs succeeded on the original attempt. The engineering archive and 32 scored shards authenticated. Independent assembly reproduced every hosted report file, and all 68 reserved or shard-boundary replays were byte exact. [Workflow](https://github.com/phierhager/rl-generalization/actions/runs/50572746836) · [Signed sources](wide_transfer/local-scope-checked-state-signed-sources.csv) · [Independent replays](wide_transfer/local-scope-checked-state-independent-replays.csv) · [Verification](wide_transfer/local-scope-checked-state-verification.json)
