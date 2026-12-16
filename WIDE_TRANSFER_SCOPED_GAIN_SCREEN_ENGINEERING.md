# Share fresh gain evidence for a frozen policy

Let $q$ be an independently verified lower bound on the ordinary reset probability of stratum zero. The scoped reset must reproduce the ordinary conditional return law in that stratum for the same fixed policy. For bounded nonnegative raw returns and a scoped return $X$, the ordinary policy value is at least $q\,\mathbb E[X]$. The existing anytime gain test can use $qX$ against the independently known reference payout. A positive crossing remains valid under the test's conditional mean null. This uses a measured return and the reset contract. It imposes no dynamics model and allows zero value in every other stratum. The independent pressure and monitoring rules govern operating harm. [Gain test](wide_transfer/sequential_readout_entry.py) · [Scoped reset interface](wide_transfer/discovery_reset_scope_study.py)

For a single candidate frozen before drawing the screen cohort, run the six authenticated neutral returns after all command-pair and exact-policy pressure checks. Apply both the existing point screen and the positive lower bound to those six returns. Continue gaining fresh evidence within the usual reserve if the point screen passes and the gain remains unresolved. This order would let a single cohort replace the extra ordinary gain audit where the reset contract supports transport. A selection among multiple candidates using the same cohort needs a separate selection-valid test. Moving the screen after pressure also changes the cost of candidates likely to fail it. [Engineering implementation](wide_transfer/scoped_gain_screen_development.py)

| Disclosed engraving case | Separate screen and gain audit | Shared evidence after pressure |
| --- | --- | --- |
| Near-oracle witness, five ordinary laws | 60/60 passed, 8,896 interactions each | 60/60 passed, 8,340 interactions each |
| Near-oracle ordinary witness under two adverse laws | 24/24 declined at command-pair pressure | 24/24 declined at command-pair pressure |
| Fixed reference submitted as a candidate | 12/12 declined, 834 interactions each | 12/12 declined, 8,340 interactions each |
| Unverified protection | Both controls refused at zero cost | Both controls refused at zero cost |

The two procedures share the same stopping rule for a raw pressure loss and the same pressure quota on successful entries. The scoped mass was 99.949%. The comparison supplies fixed witnesses in disclosed fixed laws and measures authenticated entry. All 196 engineering records reproduced byte for byte with SHA-256 `da8993f99a6c9802815328d6111b5670bdc4a05bbe550da10b94a8eb621e6489`. [Full matched records](wide_transfer/scoped-gain-screen-engineering.csv)

In the ordinary full-charge case, the shared procedure saves four resets for a candidate that passes and spends 54 extra for one that fails the screen. With those charges it reduces expected entry cost only when the chance of passing the screen exceeds 93.10%. Prior independent evidence of a strong payout, as in the checked objective handoff, is a plausible gate for testing this tradeoff. [Chart handoff engineering](WIDE_TRANSFER_LIVE_RECIPE_HANDOFF_ENGINEERING.md)

At the 139-interaction engraving clock, the fastest six-reset shared check with one fitting reset permits a 91.67% ideal early-gain ceiling under immediate detection and 95% assignment. The corresponding ceiling with separate checks is 85.23%. With four fitting resets, the figures are 86.84% and 80.39%. These are timing bounds for strong candidates with full-length resets. A live comparison would measure whether the gate selects those candidates early enough and whether the same result holds under arbitrary-time changes and fresh harm evaluation. [Early-clock calculation](WIDE_TRANSFER_RECIPE_RECOVERY_CLOCK.md)

## Test whether the gain proof survives an edit during the audit

Freeze the stationary witness and change the objective at a hidden interaction sampled uniformly within one of three prespecified windows. The transition and readout laws stay identical so that gain evidence has to reveal the edit. Under the new objective, each recipe matches the stationary witness with probability $19/81$. Receiving credit on at least five of six independent surfaces then caps the witness's oracle-normalized gain at 0.29%. [Disclosed recipe law](OFFLINE_RECIPE_GOAL_EVIDENCE.md)

| Edit window | Histories | Approvals after the edit, separate | Approvals after the edit, shared |
| --- | ---: | ---: | ---: |
| 40–700 interactions | 64 | 0 | 0 |
| 900–7,300 interactions | 64 | 0 | 0 |
| 7,350–9,000 interactions | 64 | 6 | 20 |

In 15 of the 20 late stale approvals under shared evidence, the last return was exactly the reference payout. Requiring the final return alone to pass the original point threshold would have vetoed those 15 in replay. The five remaining cases and all six stale separate approvals had no gain episode that began after the edit. Their final episode crossed the edit and still earned a high payout. The shared proof's pooled mean can conceal a measured loss of advantage even inside the release audit. A gain test that assumes a constant current mean requires evidence about the period where that assumption applies. Tests of later changes need to track the last decision-relevant outcome and keep monitoring after release. All 384 arbitrary-time records reproduced byte for byte with SHA-256 `f7b03b1185ce7b71e702f2ee3d15ba503374b6386fbeaa52251028dc69ee069e`. [Arbitrary-time matched records](wide_transfer/scoped-gain-screen-drift-engineering.csv)

Replaying all 26 stale approvals with the same randomness and an objective edit placed after entry recovered identical gain trajectories in 11 cases, six with separate checks and five with shared evidence. Ten of those edits occurred after the last surface commitment. In the other case the last commitment occurred seven interactions after the edit and used a recipe with the same target under both objectives. In this setting, the final payout can arrive after a change while supplying zero evidence about the new objective. All 26 paired attributions reproduced byte for byte. [Commitment-level replay](wide_transfer/scoped-gain-final-evidence-engineering.csv) · [Reproduction](wide_transfer/scoped_gain_final_evidence_development.py)
