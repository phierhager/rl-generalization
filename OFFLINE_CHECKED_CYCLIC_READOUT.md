# Recovering a public state from controlled trajectories

A learner recovered the decision coordinates used by the supplied-state phase controller from the disclosed protected log. It received integer readings and executed commands. The procedure identified 15 latent states and 15 cue groups and predicted **1,810 of 1,810** revealed phases in an independent half of the log. An action-blind comparison predicted **638 of 1,810**. The recovered and supplied coordinates agreed up to relabeling for all **49,920** logged decision and available-command pairs. [Supplied-state result](WIDE_TRANSFER_LOCAL_SCOPE_SUPPLIED_STATE_RESULTS.md) · [Engineering record](wide_transfer/checked-cyclic-readout-disclosed-engineering.json)

## Evidence for the state update

The procedure proposes a discrete observation layout from recurrent public symbols, short arithmetic tracks and repeated cue groups. It estimates a deterministic cyclic update for each cue and command from successive revealed states. Both independent halves must support each update in distinct episodes and agree on its effect. The candidate then has to predict the next reveal through complete gaps using only the intervening readings and executed commands. Readout candidates that pass these checks must agree on the decision directions for each available command up to relabeling. [Learner](wide_transfer/checked_cyclic_readout.py)

The two accepted phase layouts differed in orientation and gave equivalent decision directions. Shifting actions by one within calibration episodes caused the procedure to decline. The packet and thermoelastic engineering logs did not support the cyclic layout and also produced no model. On the disclosed phase trajectory prefix series, the first successful fit used 48 protected resets, with 24 in each half. [Reproduction](wide_transfer/cyclic_readout_development.py)

## Using the identified state as the guard

On the same disclosed engineering case, fit the terminal payout model using the learned relative state. A state is eligible when it recurs in at least two separate logged episodes in each half. All 15 states qualified. The fit used 96 terminal payouts and the learned readout. Exact scoring used the disclosed simulator law after the fit was fixed. [Learner](wide_transfer/checked_cyclic_return.py) · [Exact evaluation](wide_transfer/cyclic_scope_development.py)

| Measure | Expanded raw-reading guard | Repeated decision-state guard |
| --- | ---: | ---: |
| Exact protected gain | 80.00% | 99.10% |
| Active decisions outside the raw-reading guard | 0.00% | 19.38% |
| Active decisions at entirely unseen readings | 0.00% | 0.94% |
| Active decisions at unseen reading–action pairs | 2.66% | 11.62% |

The same fitted policy reached the exact optimum under each guard. The structural guard reused action evidence in a recurring decision state as its raw reading changed. The forward occupancy calculation preserved probability mass and agreed with the independent backward planning bounds. This is an engineering calculation for one disclosed law. The next prospective comparison can test whether the state guard preserves gain and responds appropriately to misspecification on fresh trajectories. [Engineering values](wide_transfer/checked-cyclic-scope-disclosed-engineering.json)
