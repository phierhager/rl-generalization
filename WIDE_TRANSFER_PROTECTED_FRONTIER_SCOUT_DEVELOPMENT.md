# Escaping repeated contexts helps only when the resulting exploration reaches useful evidence

The first course of disclosed native retrieval rarely earned a return under the original scout. Using the same public pair of current and previous readings, compare that scout with a rule that tries untried commands, then follows a shortest observed path to a reachable pair with an untried command. An observed edge stays eligible while its recorded replies agree. The rule resets its transition counts every episode. It uses neither a task-specific landmark nor the terminal outcome to select any discovery command. [Native payoff reachability](OFFLINE_NATIVE_RETRIEVAL_EVIDENCE_REACHABILITY.md) · [Scout implementation](wide_transfer/protected_frontier_scout_development.py)

Use fresh draws 2310780–2310787 in all five ordinary laws of the four previously assessed report-group families. Match the environments, draw identities, charges and protection checks. Each arm gets 96 protected resets. Score above-retreat payoffs at 8, 24 and 96 resets. For native retrieval, the evaluator also counts public key pickup, door opening and key drop. It uses those counts only in the report.

| Family | Histories with a positive return by 96 resets, repeated | Reachable untried | Positive resets, repeated | Reachable untried | Mean public contexts per reset, repeated → reachable untried |
| --- | ---: | ---: | ---: | ---: | ---: |
| Continuous first-passage restart | 40/40 | 40/40 | 1,322 | 1,440 | 71.17 → 78.61 |
| Irreversible chip firing | 40/40 | 40/40 | 3,840 | 3,840 | 42.21 → 48.74 |
| Latent ordered motifs | 28/40 | 0/40 | 47 | 0 | 26.83 → 26.83 |
| Native UnlockPickup | 0/40 | 6/40 | 0 | 8 | 14.97 → 80.08 |

Across 3,840 native resets per arm, the reachable-untried rule increased door-opening episodes from 11 to 268 and key-drop episodes from 6 to 193. In the latent motif task the public context counts were identical and changing command assignments eliminated all above-retreat evidence. In that task the public reports evolve independently of the chosen commands until the terminal payoff. These results motivate checking whether commands influence public transitions before spending the protected budget on reachability. All 960 rows independently reproduced. The comparison measures payable discovery inside an authenticated protected scope. [Complete discovery records](wide_transfer/protected-frontier-scout-development.csv)

## Check public command effects with a shared random pilot

On fresh disclosed draws 2310800–2310811, give both policies eight pilot resets with independent uniform commands and leave 88 resets for the selected scout. Measure public reading changes immediately after each protected non-retreat command. Exclude the final action and ensuing terminal report. Compare the largest difference between command-specific change rates to 255 within-episode shuffles of the command labels. The shuffles keep the observed public sequence fixed under the sharp null that commands have no effect on it. Select reachability only with a randomization tail probability of at most 0.01 and a rate difference of at least ten points. Otherwise choose the repeated assignments. The same rule applies to all families and laws. [Randomization test and matched comparison](wide_transfer/protected_command_effect_scout_development.py)

| Family | Reachability selected | Histories with a positive return after the pilot, repeated | Reachable untried | Checked choice |
| --- | ---: | ---: | ---: | ---: |
| Continuous first-passage restart | 60/60 | 60/60 | 60/60 | 60/60 |
| Irreversible chip firing | 60/60 | 60/60 | 60/60 | 60/60 |
| Latent ordered motifs | 0/60 | 29/60 | 0/60 | 29/60 |
| Native UnlockPickup | 60/60 | 0/60 | 10/60 | 10/60 |

In native retrieval, two histories earned a positive return during the common pilot, and ten more did so after switching to reachability. Across the full 96 resets, the checked choice produced 401 native episodes with a door opening and 306 with a key drop, compared with 44 and 30 for the repeated scout. The checked choice preserved all 39 positive post-pilot motif episodes from the repeated scout. The randomized effect is evidence that public readings respond to commands. Its usefulness for terminal reward remains a separate empirical question. All 2,160 rows reproduced exactly. [Matched pilot and discovery records](wide_transfer/protected-command-effect-scout-development.csv)

## A controllable display can be irrelevant to the decision

Keep the command-effect rule and both scouts fixed. In the disclosed stationary motif, add a display that reacts to a command only after the last irrevocable commitment. Its readings arrive before the terminal outcome, inside the original pilot window. All commitment observations, targets and payout rules are shared. Replay matched command sequences to verify that all decision observations and terminal payouts agree. Compare the unchanged and altered simulator on 24 fresh draws per version, with draw identities 2310840–2310863. [Shadow display and verification](wide_transfer/protected_reply_relevance_development.py)

| Display | Reachability selected by the checked rule | Histories with positive discovery, checked rule | Histories with positive discovery, repeated scout |
| --- | ---: | ---: | ---: |
| Unchanged | 1/24 | 14/24 | 14/24 |
| Controllable after final commitment | 24/24 | 0/24 | 10/24 |

Every altered pilot gave an immediate public change-rate difference of at least 22 points. The test picked up genuine control of the display and routed the discovery budget away from the scout that still obtained 18 positive episodes in the altered world. The example isolates relevance as a separate requirement from establishing a causal action effect on an observation. All 432 records independently reproduced. [Complete stress-test results](wide_transfer/protected-reply-relevance-development.csv)

## Measure the cost of keeping both discovery options available

Use fresh disclosed draws 2310880–2310891 and the same eight-reset pilot and 88-reset continuation. Compare the public-effect choice with equal allocation between the two scouts. A third rule uses equal allocation until one scout has two more positive resets than the other, then gives it three-quarters of the resets while the lead persists. Each assignment covers one complete authenticated reset, and both scouts remember only observations from the current episode. [Allocation implementation](wide_transfer/protected_scout_budget_development.py)

Before the first positive outcome, the payoff-directed rule and equal allocation give the same first-discovery distribution. In a two-world example where the pre-discovery evidence has the same law in both worlds, suppose one scout has independent success probability \(p\) and the other zero, with their roles exchanged between worlds. With an even budget \(n\), equal allocation maximizes the worst-world first-discovery probability at \(1-(1-p)^{n/2}\). To see this, follow the allocations along the all-failure history. For a given number \(k\) of first-scout resets, the two failure probabilities are \((1-p)^k\) and \((1-p)^{n-k}\). Their average is smallest at \(k=n/2\) by convexity, and randomizing \(k\) cannot improve that lower bound on worst-world failure. Correct evidence identifying the useful scout can raise the probability to \(1-(1-p)^n\).

| Family and condition | Positive histories after the pilot, public-effect choice | Equal allocation | Payoff-directed allocation |
| --- | ---: | ---: | ---: |
| Continuous restart, all ordinary laws | 60/60 | 60/60 | 60/60 |
| Chip firing, all ordinary laws | 60/60 | 60/60 | 60/60 |
| Ordered motifs, all ordinary laws | 32/60 | 23/60 | 23/60 |
| Native retrieval, all ordinary laws | 8/60 | 4/60 | 4/60 |
| Stationary ordered motifs with late display | 0/12 | 4/12 | 4/12 |

Support for both scouts restored some first payoffs under the misleading display. In the ordinary motifs and native retrieval it reduced first discovery when the public-effect rule selected the better method. The payoff-directed rule obtained just one more positive ordinary motif reset than equal allocation and gave no additional discovery in native retrieval or the display case. Evidence was too sparse for the feedback rule to concentrate those budgets. All 2,268 rows independently reproduced. [Matched allocation records](wide_transfer/protected-scout-budget-development.csv)
