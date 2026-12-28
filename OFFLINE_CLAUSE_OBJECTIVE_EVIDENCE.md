# Objective evidence in irreversible assignment logs

All registered clause assembly draws ended without a candidate proposal. The disclosed task offers a way to measure a more specific bottleneck. After an assignment policy can read the eight-variable signed clause catalogue, action order and costs, how often do its trajectories distinguish a minimum-cost objective from a maximum-cost objective? This calculation conditions on correct decoding and legal binary assignment. Both objectives apply the same feasibility rule and return a positive terminal outcome only at their chosen cost extremum. [Held-out stage counts](WIDE_TRANSFER_SHARED_PROGRAM_EXTERNAL_RESULTS.md#where-the-learner-ran-out-of-evidence) · [Task and payoff implementation](wide_transfer/shared_program_external_tasks.py)

Fix a catalogue (x) with (s_x) satisfying assignments and let (e_x) be the number that reach exactly one objective's optimum. Until one of those assignments is tried, both objectives produce the same history of payoff labels. For a uniform four-command log, a uniform binary-assignment log, and a log sampling satisfying assignments, the probability of an identifying episode is respectively (e_x/4^8), (e_x/2^8), and (e_x/s_x). A protected experiment that deliberately tries one extremum identifies the active objective in one episode whenever the cost extrema differ. A known feasible assignment already optimizes both goals when all feasible costs agree.

Each estimate uses 16,384 catalogues and exact enumeration of their assignments. A second cohort uses independent fresh catalogues. The ranges cover both cohorts with the stationary and previously disclosed signed-clause dynamics.

| Protected logging rule | Identifying episodes | Expected witnesses in 160 episodes | Fresh independent episodes for 95% witness probability |
| --- | ---: | ---: | ---: |
| Uniform over four commands at each assignment | 0.00289%–0.00290% | 0.00463–0.00464 | 103,335–103,558 |
| Uniform over complete binary assignments | 0.741%–0.742% | 1.18–1.19 | 403–404 |
| Uniform over satisfying assignments | 47.51%–47.99% | 76.01–76.79 | 5 |
| Deliberately choose one cost extremum | 91.95%–92.00% | 147.12–147.21 | 2 |

The last column uses the empirical catalogue-averaged witness probability (q) and the independent-catalogue formula (1-(1-q)^n). When replaying one fixed catalogue, use its own probability. About 8% of catalogues give the same optimal choices under both goals, so they need no objective test for this decision. The mean number of satisfying assignments was 5.16 out of 256. A separately implemented tuple enumeration reproduced feasibility, equal-cost status and the count of distinguishing assignments for 512 catalogue-law pairs. [Exact count summaries](wide_transfer/offline-clause-objective-evidence-dec14.csv) · [Enumeration and direct check](wide_transfer/offline_clause_objective_evidence.py)

This is a disclosed, restricted comparison. It assumes the rule vocabulary, assignment mapping and the two candidate payoff laws are known, and that the informative trial can be paid for on a protected reset. The counts quantify which trajectories would identify a payoff direction if the representation were available. Learning that representation from missed rewards and ruling out outside-class payoff laws remain separate empirical tests.

Reproduce with `python -m wide_transfer.offline_clause_objective_evidence --output /tmp/clauses.csv`.
