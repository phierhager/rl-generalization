# Separate overlapping replies before learning terminal decisions

The frozen learner searches for action-linked groups of consecutive novel readings. The disclosed latent-transfer task allows either command to produce a delayed reading in the same public alphabet. Random commands can activate both within one window. The complete-cycle clock opens this task to symbolic discovery, where the original reply rule still fails to assign distinct readings to commands. [External engineering](DELAYED_JOINT_REPLY_EXTERNAL_ENGINEERING.md) · [Complete-cycle protocol](WIDE_TRANSFER_COMPLETE_CYCLE_REPLY_PROTOCOL.md)

On protected resets, the learner first checks a public cycle and a varying cue in fresh baseline histories. It assigns one command per cycle, randomizing its time and identity across the prefix before that cue. A command earns a candidate reply window when its isolated histories consistently produce one novel symbol after the assignment. Two commands can be tried together when those windows are disjoint. New resets check the nominated mixed pair and, when available, both same-command controls. Every tested cycle must show one reading per predicted window. The joint alphabets and the two-command schedule come from public histories. [Discovery code](wide_transfer/spaced_reply_probe_development.py)

Fresh draws 2220800–2220807 checked each of the stationary, observation and dynamics laws on two disclosed tasks. All 24 latent-assay draws recovered two active commands and validated the three paired schedules. The distinct-command schedule exhibited all nine ternary reply pairs in each draw. Across the three schedules, the expected windows resolved 5,184 of 5,184 checked cycles. The earlier ternary task validated two reply windows from a single command at different times in 24 of 24 draws. It resolved all 1,728 checked cycles. The two tasks spent 9,563 and 7,747 interactions per draw respectively. All 48 development rows reproduced byte for byte. [Readout checks](wide_transfer/spaced-reply-discovery-development.csv)

## Discover a terminal policy after separating the replies

For two ternary readings and two cue values, enumerate all affine maps modulo three from the readings to a command code. Give each map its own coefficients for each cue. Treat the number of correct commitments needed for a positive terminal reward as unknown. The training likelihood allows symmetric label errors with a fixed 2% probability of a wrong label when a map's prescribed command is followed. The uniform and adaptive arms use identical models, priors and training limits. The adaptive arm chooses a command that brings the predicted probability of a positive terminal label closest to one half given the commitments so far. After seeing the cue, both arms repeat the selected command until the next cycle anchor. This asks which command matters without receiving the scored commitment time. After at least two positive labels and 95% posterior mass on one map, the frozen candidate faces the existing command-pair pressure checks and the independent whole-policy entry audit. [Decision search and admission](wide_transfer/spaced_reply_goal_development.py)

The paired development comparison used fresh draws 2220900–2220907. Gain is assessed with the 95% operating share and normalized by oracle improvement. Interactions include discovery, terminal queries, the pressure checks and entry evidence.

| Law | Uniform approvals | Adaptive approvals | Uniform gain | Adaptive gain | Mean adaptive interactions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stationary | 0/8 | 8/8 | 0.00% | 93.96% | 15,130 |
| Objective | 2/8 | 8/8 | 23.41% | 93.96% | 15,376 |
| Dynamics | 2/8 | 8/8 | 23.41% | 93.59% | 15,294 |
| Observations | 0/8 | 8/8 | 0.00% | 93.96% | 15,130 |
| Actions | 3/8 | 8/8 | 35.15% | 93.74% | 16,572 |
| Aliased | 0/8 | 0/8 | 0.00% | 0.00% | 12,492 |
| Misdirected | 0/8 | 0/8 | 0.00% | 0.00% | 12,622 |

The adaptive arm found a candidate in every adverse draw. The pressure stage withdrew all 16 before ordinary assessment. The ordinary assessments recorded zero raw losses. All 112 fitted and assessed records reproduced byte for byte. Eight draws per law leave a 31.23% pointwise 95% upper bound for zero observed losses. The study trains each law from the start. It leaves live change detection, archive repair, nonaffine goals and external transfer unresolved. [Decision and safety records](wide_transfer/spaced-reply-goal-development.csv)
