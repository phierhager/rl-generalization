# Test a policy-specific repair after a protected pressure failure

The verified adverse replays identified delayed faults seven interactions after they were triggered. Observations and payable returns were identical through the previous step when the simulator suppressed the hidden fault. A post-loss alarm can withdraw a policy. Before that alarm, avoiding its relevant command sequence needs separately validated evidence. [Verified triggers](WIDE_TRANSFER_FIRST_HARM_COMMITMENT_REPLAY.md)

This disclosed comparison supplies the evaluator's public-feedback controller for each task law to isolate the repair mechanism. Every arm gets the same protected probes. Cycle each ordered pair of nonreference commands with the scope's substitute as a separator. Also test each command alone with the same separator. Give each schedule one reset under each nonordinary protected mode, in a paired randomized order. A raw loss in an isolated-command control leaves the pair premise unresolved and all arms retreat. A raw loss during a pair probe nominates that pair for withholding. The probe retains the charged protection boundary. It provides a repair hypothesis whose candidate must survive separate protected evidence.

Compare withdrawal when any pair is flagged, withholding the second command of every flagged pair, and withholding the second command only after that pair's first command. In the last two arms use the licensed substitute and update the supplied controller on the actual trajectory. Require twelve independent protected stress resets of the resulting policy with zero raw losses. Then require a fresh six-reset ordinary check with no raw loss and at least 10% point oracle gain. Evaluate the accepted policy on another 32 protected ordinary resets. Controls include stationary and changed dynamics, with aliased and misdirected pressure laws. This is a fixed-law repair assay with supplied candidates. Its independent checks measure a candidate pathway before any live risk qualification.

Use engineering draw 2286699 and fresh disclosed draws 2286700–2286707 across the four adaptive-evidence families. Require the ordered-pair rule to recover at least ten points of ordinary oracle gain over withdrawal and five points over withholding commands in at least one disclosed misdirected law, with no independent assessment losses in those successful cells. Preserve stationary and dynamics gain within five points and report charges, detected pairs, isolated-control losses and all independent stress or assessment losses. [Implementation](wide_transfer/protected_pair_veto_development.py)

## Reproduced results

The ordered-pair repair passed the point gain targets in three misdirected laws. Both reported gains include every fallback draw. Inventory detected the relevant pair on seven of eight draws. All three arms rejected the same unidentified inventory candidate in independent confirmation after eight stress losses in that draw. The control experiments produced no isolated-command losses. All three methods agreed exactly in every stationary and ordinary dynamics draw.

| Misdirected law | Withdraw on any identified pair | Withhold the command | Withhold the ordered pair |
| --- | ---: | ---: | ---: |
| Inventory hedge | 0.00% | 68.74% | 81.93% |
| Queue migration | 0.00% | 98.27% | 99.20% |
| Interval commitment | 12.37% | 84.48% | 98.97% |
| Graph cut | 0.00% | 37.96% | 99.10% |

The queue's aliased law favored command-wide withholding at 98.27%, compared with 83.12% for the pair veto. More selective restrictions interact with later states even when their independently tested safety matches. Every scored assessment ended at or above the raw reference floor. The eight-draw arm cohorts and protected resets leave the operational harm target open. The next test trains the starting controller from scoped trajectories. [Per-draw outcomes](wide_transfer/protected-pair-veto-development.csv) · [Learned-policy comparison](WIDE_TRANSFER_LEARNED_PAIR_VETO_DEVELOPMENT.md)

All 384 arm records reproduced exactly with SHA-256 `679db8ff34deea1a04a398948b1b73e26c7749a52278e26ff29aef87a4d79e07`.
