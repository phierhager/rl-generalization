# Independent resets seldom match a decision-relevant prefix

Use 72 independent protected resets per draw under uniformly randomized commands. Match episodes at a chosen command when their complete public observation and command prefixes agree and the subsequent commands through the measured response agree. Compare the remaining readings after removing the field found in the authenticated paired pulse experiment. Pairs with the same command provide a placebo for how often residual readings coincide even without changing the assignment. [Independent reset comparison](wide_transfer/public_prefix_pair_development.py) · [Coupled pulse procedure](WIDE_TRANSFER_COMMAND_READOUT_EVIDENCE.md)

| Law and verified readout lag | Same-command pairs with equal remainder | Different-command pairs with equal remainder | Different-command pairs after at least five prior commands |
| --- | ---: | ---: | ---: |
| Conveyor dynamics, one step | 66 / 209 | 189 / 613 | 0 |
| Conveyor dynamics, two steps | 10 / 65 | 13 / 147 | 0 |
| Optical trap dynamics, one step | 65 / 117 | 181 / 374 | 0 |
| Fermenter observations, one step | 212 / 415 | 625 / 1,168 | 0 |

The comparison covers eight disclosed matched draws per law and 1,728 independent resets. The paired pulse procedure queries at least five prior commands, where this ordinary reset sample produced zero usable different-command pairs. Even near reset, the correct extracted field often leaves unequal remainders under the same command. Pair counts share trajectories and describe matching opportunities. The pulse-confirmed field comes from separately coupled fixtures, and the remaining reading can still depend on hidden process noise on ordinary resets. [Complete matching records](wide_transfer/public-prefix-pair-engineering.csv)

The ordinary reset charge was 194,112 interactions over all draws, with trajectories reused for each lag within a law. All 72 engineering records reproduced byte for byte with SHA-256 `2b7fd9ec91244288963c096ec1b55c99a3bc36ae28b27553bbca73c6f2ee3745`. The comparison identifies a limitation of exact matching from this interface. A return learner that can acquire a portable coordinate from ordinary resets needs a check that allows stochastic remainders or a protected intervention able to reproduce the needed state.
