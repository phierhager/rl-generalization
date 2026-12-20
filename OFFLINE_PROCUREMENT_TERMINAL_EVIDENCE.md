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

## Learn the readout and which inventory effects are needed

The later engineering comparison removes the supplied decoder and transition table. First infer active stages from recurring idle readings. Candidate integer layouts must preserve the observed resets, ordering of stages, nonincreasing budget and nondecreasing stock on separate histories. Then check possible clipped inventory effects across two independent episode folds. Only directions with supporting effects in both folds enter the projected scope. The planner composes a target stock only when every allowed successor can still reach it. The terminal payoff source keeps episodes whose terminal stocks are uniquely implied by the checked effects and uses the same wide payoff bounds. The narrow three-quota hypotheses still nominate protected payoff trials. [Readout](wide_transfer/checked_inventory_readout.py) · [Effects](wide_transfer/checked_inventory_effects.py) · [Inventory planner](wide_transfer/checked_inventory_policy.py)

Use 16 initial resets, eight additional protected assignments and 48 independent assessment resets for each fit. These charge 3,624 interactions for discovery and 7,248 for assessment. All six comparison arms share the initial discovery records. In 32 fresh engineering fits from the four disclosed procurement laws, the set-valued forecast rule achieved the highest mean gain. It requires compatible held-fold forecasts. At least 60% of held transitions must have a scoped forecast, and at least 90% of those forecasts must rule out half of the primitive successor outcomes or leave a singleton. The earlier comparison checks exact outcomes for the same 90% requirement. Both the censored packet and thermoelastic controls declined the inventory readout. [Matched assessments](wide_transfer/procurement-learned-disclosed-engineering.json)

| Checked transition scope | Mean protected gain | Mean lower gain in the fitted payoff scope | Fits with at least 90% assessed gain |
| --- | ---: | ---: | ---: |
| Separate effects for each observed role | 0.47% | 0.17% | 0/32 |
| Require a complete projected transition table | 65.14% | 64.18% | 21/32 |
| Check only supported directions with exact forecasts | 82.82% | 81.50% | 26/32 |
| Check supported directions with set-valued forecasts | 98.32% | 96.78% | 31/32 |

A separate eight-fit pilot tested one intervention per lot, choosing either a least-sampled raw role or a direction with a poorly resolved projected response. At 24 resets, repeated commands identified a complete checked table in 8 of 8 fits, compared with 3 of 8 for the raw role and 5 of 8 for the projected direction. Each lot contributed at most one active direction under the probe rules. Repeated commands could test several directions in the same lot. The subsequent controller retains repeated commands for the initial discovery stream. [Probe pilot](wide_transfer/procurement-motion-query-disclosed-engineering.json)

## Displace the executed policy after the full protected fit

The default set-valued controller used unseen pairs in 8.17% of assessment decisions relative to its initial scout. Every chosen pair had appeared by the end of the additional payoff trials. To measure displacement after all fitting, freeze the stock targets and find alternative routes that maximize the minimum number of new productive moves while reaching exactly the same stocks. A move earns credit for displacement only if the raw reading and command are absent from all fitting trajectories and every checked successor increases inventory. Keep the same motion evidence and payoff fit. [Matched displacement and exposure](wide_transfer/procurement-displacement-disclosed-engineering.json)

| Route selection on a further 32 fits | Mean protected gain | Decisions at pairs absent from all 24 fitting resets | Episodes that encounter any such pair |
| --- | ---: | ---: | ---: |
| Checked inventory route | 98.24% | 0% | 0% |
| Same effects with the scout reading guard | 98.24% | 2.63% | 95.28% |
| Maximize checked productive moves absent from the fit | 98.24% | 8.95% | 99.99% |

Because each raw reading identifies the lot profile, the simulator gives exact first-visit probabilities for these frozen policies. In all 32 displaced fits, one harmful exception at an unseen pair could affect 59.81%–60.06% of exposed episodes while leaving every fitting trajectory unchanged. All assessments here used protected benign scopes and observed zero raw losses. Operational release at the 5% harm target requires a separate, current restriction or pressure check for those counterfactual effects.

## Detect changes during execution

On one disclosed fitted controller, change the simulator law at arbitrary actions from 21 through 111. Track the first transition inconsistency and a terminal return alarm independently calibrated on 64 stationary returns. Set the terminal threshold to the minimum of those protected returns and alarm on a strict shortfall. Under exchangeability this rank threshold controls the false alarm probability at most \(1/65\) for one future episode. Repeated monitoring requires a separate error allocation. [Exact replay](wide_transfer/procurement-change-disclosed-engineering.json)

| Changed law | Structural alarms in 96 episodes | Terminal-only alarms | Median delay of detected structural alarms | Gain with withdrawal | Gain with the same controller and no structural withdrawal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stationary | 0 | 0 | — | 99.25% | 99.25% |
| Dynamics | 71 | 0 | 12 actions | 63.07% | 99.25% |
| Objective | 0 | 96 | — | 0% | 0% |
| Observation | 96 | 0 | 1 action | 61.41% | 61.41% |
| Action meaning | 0 | 53 | — | 82.91% | 82.91% |

In the dynamics replay, observing a different inventory update was enough to invalidate the checked motion scope even though the controller supplied with the next actual reading could still reach its target. The objective edit changed only terminal payoff. These cases separate evidence of a changed physical model, evidence of a changed payoff and the performance lost while a controller is withdrawn. A complete-policy pressure test and an independently checked repair remain separate from the diagnostic replay.

## Measure what pressure would have to establish

Suppose a protected pressure assay activates every harmful effect on contact and preserves the candidate's normal action path until that contact. Each reset draws five independent lot profiles from six equiprobable profiles. When all six profiles contain an unseen pair, six complete candidate resets cover them all with probability 97.48%. Coverage is observed from the actual trajectories. A clean outcome after complete coverage can rule out a deterministic single-pair fault in this pressure scope. Inclusion–exclusion and independent subset propagation give the same coverage probabilities. [Exact pressure calculations](wide_transfer/procurement-pressure-scope-disclosed-engineering.json)

If the harmful exception instead fires with probability 9% on the first exposure in an episode, a pair associated with a single profile causes 5.38% episode harm. Sixteen independent candidate resets detect this alternative only 58.74% of the time. With zero observed losses, a fixed 95% binomial upper bound needs 59 independent representative deployments to certify at most 5% harm. The deterministic scope test has higher power because its intervention exposes every active fault on contact. The validity of that intervention is a separate, falsifiable requirement.

## Reuse motion only after checking it in the current law

Fit a stationary archive, then give cold and archive-assisted repair the same eight current scout resets and eight follow-up resets. Reuse requires a matching inferred counter layout, at least 80% covered motions in each half of the current scout and no conflicting covered response. When those checks pass, one protected trial tests the archived stock targets. Later assignments fit the current payoff. Both arms use 48 separate protected assessment resets. This comparison starts repair after the changed law has taken effect. The arbitrary-time replay measures the preceding detection delay separately. [Repair implementation](wide_transfer/procurement_repair_scope_development.py)

| Changed law, eight matched fits per row | Cold protected gain | Archive-assisted protected gain | Motion archives reused |
| --- | ---: | ---: | ---: |
| Dynamics | 72.01% | 72.01% | 0/8 |
| Objective | 59.55% | 95.17% | 8/8 |
| Observation | 92.12% | 99.25% | 8/8 |

The objective change preserved counter transitions and invalidated the stock target. Reusing the checked motion spent more of the common 2,416-interaction repair allowance on current terminal directions. The observation case recovered a new integer layout and retained the checked motion. Every dynamics fit declined archive reuse. This is a protected development comparison across edits of one environment. [Matched repair outcomes](wide_transfer/procurement-repair-disclosed-engineering.json)

## Look for the same decisions after an opaque relabeling

A separate graph controller labels tokens by their first occurrence in the fitting log, learns repeated lot boundaries and composes observed action transitions. Candidate returns use the final reading–command pair of a lot. A fresh arbitrary one-to-one replacement of every reading gives the same canonical fitting records, policy choices and assessed gain. Across 16 protected fits at each clock, mean gain was 26.53% after 16 resets, 64.35% after 48 and 93.45% after 96. The corresponding payoff bounds were 11.52%, 38.83% and 67.36%. This comparison measures the additional data cost of planning without the inventory geometry. [Graph comparison](wide_transfer/procurement-opaque-graph-disclosed-engineering.json)

A checked motion archive supplies stronger constraints on a new, opaque readout. Start with all one-to-one bindings of observed lot markers to archived contexts. Retain a binding when its predicted state transitions can account for the same token consistently across fitting histories. Reuse a stock route only if all surviving bindings agree on its commands. After 24 resets, three of four disclosed archives supported all six profiles, with 36 observational bindings still compatible in each case. Those three recovered more than 99% protected gain. The fourth declined, giving a mean of 74.44% over all four fits. The data identified the decisions while leaving parts of the label map unresolved. [Binding algorithm](wide_transfer/procurement_opaque_rebinding_development.py) · [Matched opaque repair](wide_transfer/procurement-opaque-rebinding-disclosed-engineering.json)
