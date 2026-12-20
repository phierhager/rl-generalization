# Use whole plans to identify a terminal payoff from protected experience

The first live comparison on the disclosed multi-quota procurement mechanism obtained 3.63% of the oracle improvement in the nominated objective condition. The task has a token budget, irreversible purchases, several stocks and a terminal score pooled over five independently arriving lots. The exact planner reaches 99.25% of the oracle gain envelope under the learner's raw-reading guard after eight protected fitting resets in that condition. Requiring the exact reading and executed command to have appeared permits 33.08% gain after eight resets and 82.71% after 16. Bellman recursion and enumeration of all candidate schedules agreed at every budget. These ceilings supply the true transitions and payoff to the planner. [Earlier live results](WIDE_TRANSFER_LIVE_ACTION_HISTORY_SCOPE_TRANSFER_EXTERNAL_RESULTS.md) · [Exact support calculations](wide_transfer/procurement-terminal-disclosed-engineering.json)

## Infer only the payoff of each reachable terminal stock

Supply the disclosed observation decoder and commitment transitions. Index terminal stock by lot profile and let each entry of $f$ be an unknown bounded payoff between zero and one. Set the payoff of the empty stock to zero. In each episode $i$, the vector $x_i$ counts visits to terminal stocks, and $y_i$ is the terminal return above retreat scaled to the five lots. The simulator multiplies each lot payoff by a grade between 0.985 and one. The linear constraints are

$$
y_i \le x_i^\top f \le y_i/0.985.
$$

An additional constraint can require that adding an available unit to a stock preserves or raises the payoff. For each proposed stock portfolio, minimize its average payoff over all feasible $f$. With the continuous monotone model and 16 repeated-command resets, the lower gain for the objective condition was 48.71%, compared with 97.80% after 48 resets. The same equations without monotonicity gave 24.33% and 97.78% at those clocks. This calculation assumes terminal stock sufficiency and additive lot returns, and checks the evidence in the specific stock directions needed for the policy. [Payoff bounds and matched source](wide_transfer/procurement_terminal_evidence.py)

## Collect evidence along a portfolio likely to succeed

Compare four ways to assign commands after a common eight-reset scout stream. Keep the decoder, available transitions, wide payoff constraints and charge identical. The fixed whole-plan arm chooses a stock for each profile using the initial quota hypotheses. The adaptive whole-plan arm recomputes this choice after every return. The one-lot arm uses the same adaptive nomination for the first lot and leaves all later lots at retreat. Repeated commands continue the scout rule. The quota hypotheses nominate queries. The continuous monotone bounds score every fitted portfolio. A strong pooled return can identify several individual payoffs because every lot has an upper bound of one. [Matched protected procedure](wide_transfer/procurement_directed_evidence.py)

| Assignment after the shared scout | Mean gain lower bound at 12 resets | Mean gain lower bound at 16 resets | Fits with a 90% lower bound at 16 resets | Mean gain lower bound at 24 resets |
| --- | ---: | ---: | ---: | ---: |
| Repeated commands | 31.67% | 51.09% | 1/32 | 73.79% |
| Fixed whole plan | 71.86% | 74.17% | 7/32 | 74.42% |
| Adaptive one-lot plan | 52.95% | 74.45% | 3/32 | 90.39% |
| Adaptive whole plan | 90.04% | 97.25% | 31/32 | 97.94% |

Each of four disclosed laws contributes eight matched protected fits. The 16-reset clock charges 2,416 interactions. At 12 resets the adaptive whole plan put 29 of 32 fits above an 80% lower bound. At 16 it put all 32 above 80%, and the fitted portfolios had 98.73% mean exact gain under the disclosed law. These are engineering comparisons with supplied transitions and protected resets. An independently checked release would also require operational pressure and current evidence for the payoff scope. [All matched fits](wide_transfer/procurement-directed-disclosed-engineering.json)

For a fixed portfolio, widen both sides of every stock-payoff constraint by the same allowance per lot. Minimize that allowance over compatible payoffs with gain at or below 80%. At 16 resets, the mean required allowance was 15.68 percentage points for adaptive whole plans, 4.36 for fixed whole plans, 0.60 for one-lot trials and 0.06 for repeated commands. This radius is a sensitivity to the specified error in aggregate return constraints. An independent bracket check resolved 12 radii, and a fractional-payoff fixture ruled out all narrow quota proposals while retaining the continuous stock constraints. Changing untested trajectory dynamics or violating stock sufficiency can require different evidence.
