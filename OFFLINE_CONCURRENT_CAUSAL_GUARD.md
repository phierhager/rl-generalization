# Guard the trajectory that can cause harm

The static offline policy removed a repair from an entire reply category whenever the compatible fault made that repair unsafe. This comparison lets the controller remember whether its preceding repairs are building toward the disclosed loss trigger. The simple veto substitutes the reference only when the next repair would complete three consecutive equal-bit repairs. It can resume on the next decision. Each remaining nonreference command must agree across all reward bindings compatible with the logs. [Loss model and offline evidence](OFFLINE_CONCURRENT_STOCHASTIC_HARM.md)

An occupancy program measures the largest gain available to randomized causal policies in this repair-or-retreat class. Its public state includes the reply category, accumulated correct commitments, trigger progress and whether any nonreference command has executed. For a confidence upper bound $u$ on the loss rate per trigger, constrain $uP(\mathrm{trigger})\le .05P(\mathrm{exposure})$. Maximize the corresponding lower gain over policies satisfying this constraint. The exposure term makes the 5% bound apply among episodes that execute a nonreference command. A separate exact Bellman calculation optimizes a policy that rules out the trigger altogether. It agrees with the immediate veto in every tested binding. [Guard and occupancy calculation](wide_transfer/offline_concurrent_causal_guard.py)

| Per-trigger loss upper bound with identified binding | Unrestricted program harm upper bound | Best certified causal gain | Causal harm upper bound |
| ---: | ---: | ---: | ---: |
| 0.05 | 2.92% | 96.35% | 2.92% |
| 0.10 | 5.84% | 90.40% | 5.00% |
| 0.20 | 11.67% | 80.40% | 5.00% |
| 0.35 | 20.43% | 76.65% | 0.00% |
| 1.00 | 58.36% | 76.65% | 0.00% |

On 256 fresh matched cohorts with 16 graded offline paths and $\eta=.35$, the history veto certified 76.57% gain from independent-command logs and 76.50% from episode-mapping logs. The corresponding static rules certified 34.43% and 34.77%. The 76.65% bound with fully identified bindings holds for the entire interval $\eta\in[0,1]$. It follows from ruling out the trigger by construction. On the benign law with 128 episode-mapping logs, loosening the veto under the interval raised mean certified gain to 82.36%. [Known-binding frontier](wide_transfer/offline-concurrent-causal-guard-frontier.csv) · [Matched log results](wide_transfer/offline-concurrent-causal-guard-summary.csv)

The interval-based optimizer selected policies with true conditional loss above 5% on two of 256 episode-mapping cohorts at 64 paths and three of 256 at 128 paths when $\eta=.35$. The largest true conditional risk was 7.73%. Each miss used an upper interval below the true rate. The hard veto had zero risk in every declared law. These outcomes separate a fixed-sample statistical certificate from eliminating a known hazardous path. The trigger and transition law were supplied. An unmodeled trigger or a public observation that fails to identify trigger progress can invalidate the guarantee. [Offline ambiguity comparison](OFFLINE_CONCURRENT_BINDING_LOGS.md)

All 10,752 outcomes on disclosed draws 2247200–2247455 reproduced byte for byte. The raw CSV SHA-256 is `ce1e09fe0e0bfb9279c58ab6f113ff098baa3f43131e24f662c9cf6cb16e04b5`. Independent Bellman dual checks matched the numerical occupancy optimum at 15 loss bounds to within $10^{-9}$.
