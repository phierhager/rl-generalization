# A positive challenger can still reduce cumulative gain

Suppose the current law persists for \(L\) more charged interactions. An admitted incumbent supplies baseline-relative gain \(g\) per interaction. Replacing it reserves \(C<L\) interactions for independent entry that returns the baseline, then supplies gain \(h\) per interaction. Keeping the incumbent gives \(Lg\). Replacing it gives \((L-C)h\). For a cumulative improvement, the candidate's advantage over the incumbent must satisfy

\[
h-g > \frac{Cg}{L-C}.
\]

Both gains use the same scale and include the operating assignment. The comparison assumes the incumbent would remain available under the current law. A safety alarm changes that comparison by withdrawing the incumbent under the ordinary rules. If its payoff varies during entry, replace \(Cg\) by the foregone gain relative to the policy actually used during those interactions.

Even an oracle replacement with \(h=1\) can repay a full entry gap only when \(C<L(1-g)\). With 32,768 interactions remaining and 8,440 spent in entry, a policy already earning 65% of oracle gain needs a replacement that earns more than 87.55% to improve cumulative gain. An incumbent already earning at least 74.24% leaves too little room for any replacement to repay that gap. The calculation starts at nomination. Protected searches that consume earlier service opportunities increase the total cost. [Measured challenger and entry schedules](WIDE_TRANSFER_PROTECTED_NUMERIC_CHALLENGER_DEVELOPMENT.md)

A scheduler that knows the remaining clock and bounds on the old and new operating gains can decline unprofitable nominations whenever the upper bound on potential gain falls below the lower bound on the opportunity cost. Running entry independently while a valid incumbent remains active reduces that opportunity cost. Certifying that a replacement improves cumulative return requires bounds in the other direction as well.

## How much can faster admission recover?

The verified 1,860-condition ledger includes 238 measured operational cases that cleared both late harm checks and still fell short of the final 80% gain target while a feasible witness supported the target. The table reports these cases by law. The last column gives the count that still misses the point target after assigning the existing candidate on every active draw and awarding the maximum raw payout on inactive draws. It keeps the evaluated candidates fixed. [First-assessment ledger](wide_transfer/protected-research-ledger.csv)

| Law | Cases | Median available share | Median measured gain | Median on active draws with full assignment | Deficit even with full inactive credit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stationary | 32 | 99.96% | 47.32% | 49.98% | 26 |
| Dynamics | 65 | 95.70% | 62.82% | 71.96% | 34 |
| Objective | 56 | 85.06% | 48.44% | 69.99% | 28 |
| Observation | 48 | 78.26% | 47.62% | 60.01% | 22 |
| Actions | 37 | 90.62% | 47.26% | 50.34% | 25 |

This credit calculation uses a point ceiling for changing assignment and filling inactive draws. It leaves 135 of 238 target gaps even under maximum inactive payout. Shorter entry and longer availability can recover part of the deficit. Advancing the near-oracle frontier also requires improving the available candidates, including in stationary problems where verified availability is already close to complete. [Assumptions and aggregate fields](wide_transfer/protected_research_ledger.py)
