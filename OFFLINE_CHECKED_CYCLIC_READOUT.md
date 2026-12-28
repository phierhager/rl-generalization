# Recovering a public state from controlled trajectories

A learner recovered the decision coordinates used by the supplied-state phase controller from the disclosed protected log. It received integer readings and executed commands. The procedure identified 15 latent states and 15 cue groups and predicted **1,810 of 1,810** revealed phases in an independent half of the log. An action-blind comparison predicted **638 of 1,810**. The recovered and supplied coordinates agreed up to relabeling for all **49,920** logged decision and available-command pairs. [Supplied-state result](WIDE_TRANSFER_LOCAL_SCOPE_SUPPLIED_STATE_RESULTS.md) · [Engineering record](wide_transfer/checked-cyclic-readout-disclosed-engineering.json)

## Evidence for the state update

The procedure proposes a discrete observation layout from recurrent public symbols, short arithmetic tracks and repeated cue groups. It estimates a deterministic cyclic update for each cue and command from successive revealed states. Both independent halves must support each update in distinct episodes and agree on its effect. The candidate then has to predict the next reveal through complete gaps using only the intervening readings and executed commands. Readout candidates that pass these checks must agree on the decision directions for each available command up to relabeling. [Learner](wide_transfer/checked_cyclic_readout.py)

The two accepted phase layouts differed in orientation and gave equivalent decision directions. Shifting actions by one within calibration episodes caused the procedure to decline. The packet and thermoelastic engineering logs did not support the cyclic layout and also produced no model. On the disclosed phase trajectory prefix series, the first successful fit used 48 protected resets, with 24 in each half. [Reproduction](wide_transfer/cyclic_readout_development.py)

## Using the identified state as the guard

On the same disclosed engineering case, fit the terminal payout model using the learned relative state. A candidate command and the reference both need evidence in that state in at least two separate logged episodes in each half. All 15 states qualified. The fit used 96 terminal payouts and the learned readout. Exact scoring used the disclosed simulator law after the fit was fixed. [Learner](wide_transfer/checked_cyclic_return.py) · [Exact evaluation](wide_transfer/cyclic_scope_development.py)

| Measure | Expanded raw-reading guard | Repeated decision-state guard |
| --- | ---: | ---: |
| Exact protected gain | 80.00% | 99.10% |
| Active decisions outside the raw-reading guard | 0.00% | 19.38% |
| Active decisions at entirely unseen readings | 0.00% | 0.94% |
| Active decisions at unseen reading–action pairs | 2.66% | 11.62% |

The same fitted policy reached the exact optimum under each guard. Every discovered state–command pair appeared in at least 38 independent resets in the first half of the log and 37 in the second. The structural guard reused evidence at that level when raw readings changed. The forward occupancy calculation preserved probability mass and agreed with the independent backward planning bounds. This is an engineering calculation for one disclosed law. The next prospective comparison can test whether the state guard preserves gain and responds appropriately to misspecification on fresh trajectories. [Engineering values](wide_transfer/checked-cyclic-scope-disclosed-engineering.json)

## The risk left by unseen effects

For each active reading–command pair absent from the finite training log, construct an alternative that produces a harmful terminal outcome on its first occurrence. The likelihood of every logged trajectory stays identical, since none contains the edited pair. The reference action leaves these pairs untouched. Exact first-visit calculation in the disclosed simulator gives the harmful alternative's deployment risk, because it agrees with the benign law until the pair occurs.

| Guard | Probability of visiting any unseen pair | Largest probability for one unseen pair | Unseen pairs with a visit probability above 5% |
| --- | ---: | ---: | ---: |
| Expanded raw-reading guard | 96.09% | 12.73% | 17 |
| Repeated decision-state guard | 99.99998% | 13.25% | 76 |

The 11.62% unseen-pair rate for the state guard is a fraction of decisions. The one-pair alternative has a 13.25% probability of harm among deployed episodes. A mixture with the reference can restrict unconditional harm to 5% by deploying the fitted policy on at most 37.75% of episodes. The alternative lies outside the protected simulator law used to measure the 99.10% gain. Rejecting such effects requires independent evidence that reaches their decision directions or an independently justified scope restriction. [First-visit calculation](wide_transfer/cyclic_untested_effect_risk.py) · [Engineering values](wide_transfer/checked-cyclic-untested-effect-risk.json)

### Which unseen pairs require a check?

Keep the policy fixed and suppose a perfect check can rule out an arbitrary harmful effect at one chosen reading–command pair. If at most one remaining pair can fail, checking every pair with an episode visit probability above 5% is necessary and sufficient. For an allowance of \(k\) simultaneous exceptions, the sum of the \(k\) largest unchecked visit probabilities gives a sufficient harm bound. Checking the largest probabilities first minimizes the number of checks for this bound. An unrestricted set of failures requires the probability of visiting any remaining pair. That probability accounts for dependencies between visits and can be computed directly on this disclosed simulator. [Exact forward recursion](wide_transfer/cyclic_untested_effect_risk.py)

| Allowed exceptions | Raw-reading guard checks | Decision-state guard checks | Decision-state harm upper bound |
| --- | ---: | ---: | ---: |
| One | 17 | 76 | 1.92% |
| Two | 36 | 76 | 3.83% |
| Four | 56 | 207 | 4.48% |
| Any, using fixed visit-probability order | 70 | 332 | 4.66% |

With 76 checked pairs, the state guard still reaches at least one unchecked pair in 97.21% of episodes. With 331 checks in this order it reaches 5.57%, and with 332 checks it reaches 4.66%. An independent backward recursion verified the individual probabilities and the residual risks. The counts price perfect pair validation on the disclosed law. Practical release requires evidence for the assumed exception scope or a whole-policy audit under the operating law. For one frozen policy, 59 independent, representative, exposed episodes with zero observed harms suffice for a one-sided 95% binomial upper bound below 5%. A protected audit needs an outcome that reliably represents operational harm at the same assignment. [Validation frontier](wide_transfer/checked-cyclic-validation-frontier.json)

## Monitoring arbitrary-time edits

An engineering replay used a model fitted from uncoded stationary readings. A new observation is checked against the predicted state after each executed command. An unreadable symbol or a contradictory reveal withdraws the candidate for the rest of that episode. In 96 paired traces per law with changes inside the episode, the monitor detected every dynamics, observation and command-semantics edit. Median delays were three, one and three interactions respectively. There were zero pre-edit alarms and zero alarms across the stationary traces. [Monitor reproduction](wide_transfer/cyclic_scope_change_development.py)

The pure objective edit preserved all transition predictions and reduced mean gain from 93.78% to 69.93%, with zero structural alarms. Each fixed law's refit recovered all calibration reveals again from its independently split protected logs. These results show when structural evidence can invalidate the learned state and why return evidence needs its own check. [Engineering traces](wide_transfer/checked-cyclic-scope-change-engineering.json)

## Anchor the return watch before deployment

On 64 paired engineering streams, the existing paired-gain watch detected 64 objective edits when its 16 calibration returns came from independent pre-edit trials. With calibration gathered during operation it detected 13. Fifty-four edits arrived during live calibration, and that watch detected three of them. Both watches detected all ten later edits and produced zero alarms on the 64 stationary controls. With a prior anchor, detection took a median of eight terminal returns after the first edited rollout. [Reproduction](wide_transfer/cyclic_return_watch_development.py) · [Per-stream outcomes](wide_transfer/checked-cyclic-return-watch-engineering.json)

The prior anchor costs 16 protected returns. A live mechanism can reuse independent returns already collected for the same policy's positive gain certificate. This replay measures how calibration timing affects detection in the disclosed phase law. [Existing paired-gain watch](wide_transfer/paired_gain_watch.py)

## Check the structure of the changed update

Keeping the pre-edit readout makes it possible to repair the action effects separately. A proposed additive update assigns one shift to the public cue and one to the executed command. Observed cue–command effects form a bipartite graph. Within a connected component they determine every implied cue–command shift, since the fitted node potentials differ only by a common offset. Alternating sums around observed cycles provide checks of the additive assumption. The engineering procedure requires at least two independent cycles and then checks all complete reveal gaps in a separate set of episodes.

On the disclosed phase dynamics edit, the additive update predicted every validation reveal in all 12 blocks of eight resets, using four resets for fitting and four for checking. A full update table with the same minimum of one observation per cell passed one of those 12 blocks. In 11 blocks the validation log directly exercised cue–command cells absent from the fit, covering 15 such block–cell pairs. Shifting the calibration actions by one caused every additive check to fail. This measures the sample savings from reusing a checked observation layout and testing an additive transition hypothesis. [Reproduction](wide_transfer/cyclic_additive_repair_development.py) · [Engineering comparisons](wide_transfer/cyclic-additive-repair-disclosed-engineering.json)

## Direct exploration toward falsifiable directions

An exact evidence-design calculation uses four equiprobable public cues, four commands, and an independent probability of 0.28 for a revealed state at each next decision. A measurement is usable when two successive states are revealed. The additive target is a connected cue–command graph with two independent cycles. The table target requires all sixteen cells. The directed scout chooses a command after seeing the cue to maximize the remaining probability of reaching its target.

| Evidence design | Usable measurements for 90% acquisition probability | Interactions for 90% acquisition probability |
| --- | ---: | ---: |
| Directed additive design | 13 | 205 |
| Uniform additive design | 17 | 257 |
| Directed full table | 33 | 453 |
| Uniform full table | 79 | 1,033 |

These are fixed budgets in the stated acquisition model. The graph records which update directions can be identified and which structural constraints have evidence. Later prediction checks and a return audit remain separate evidence. [Exact calculation](wide_transfer/cyclic_query_evidence_budget.py) · [Budget table](wide_transfer/cyclic-query-evidence-budgets.json)

## Repair the update and reuse the payoff score

The payoff fit scored an action by the relative state it was predicted to reach. It learned that score from 96 stationary terminal returns. After a dynamics edit, it retained the score and replaced the checked transition effects using eight protected resets, split between fitting and validation. The exact protected gain rose from 83.83% with stale effects to **99.10% with repaired effects** in all 12 disclosed engineering blocks. The stationary score earned 98.56%. The exact comparison supplied the current phase to both policies to isolate the effect of repairing the action map.

Under the objective-only edit, the unchanged transition model and stale payoff score earned 43.46%. The two edits show why payoff evidence and transition evidence must be checked separately. Live recertification still needs current candidate returns under the scope in which the repaired policy will operate. [Reward-fit and transport calculation](wide_transfer/cyclic_relative_credit_development.py) · [Engineering values](wide_transfer/cyclic-relative-credit-disclosed-engineering.json)
