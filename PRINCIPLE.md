# When offline data can support improvement beyond its action support

## The certificate concerns the gain over a reference

An absent action is certifiable when every credible model gives the resulting policy a positive expected gain over the same reference. A credible set can use direct action evidence, shared transition parameters inferred from other decisions, and a stated bound on structural error. If two admissible models give identical logged trajectories and opposite signs of gain, the logs alone cannot resolve the sign. The same-log stress tests in this repository exhibit that failure. [Pilot and held-out results](RESULTS.md)

For a joint model set $\mathcal C(D)$, freeze a candidate $\pi$ and a reference $b$. With $G_M(\pi)=J_M(\pi)-J_M(b)$ and nominal gain $\widehat G$, define

$$
U_-(\pi,b)=\sup_{M\in\mathcal C(D)}\{\widehat G-G_M(\pi)\}.
$$

Deploy at a displacement budget only if $\widehat G-U_-$ clears the minimum gain. Compute both returns in the same model. On the event that the true model lies in the set, the bound holds simultaneously for the policies considered by the optimizer. This controls the probability of certifying any harmful policy per fitted dataset. Harm conditional on deployment is a distinct quantity, measured over independent held-out draws.

## Coverage is directional

Fix a finite horizon and the same start distribution. Write $\delta r$ and $\delta P$ for the change from the nominal model to a competing model. The correction to the candidate return is exactly

$$
J_M(\pi)-J_{\widehat M}(\pi)=\sum_t\mathbb E_{d^\pi_{M,t}}\big[\delta r+\delta P V^\pi_{\widehat M,t+1}\big].
$$

This follows by expanding the Bellman recursion at each time and telescoping under the competing model. Subtract the corresponding correction for $b$ to obtain the error in gain. At first order, replace the competing occupancies by nominal occupancies. The result is a paired derivative $W$ against model perturbations. Common errors can cancel, and a transition error matters when its possible successor states have different remaining values. For a finite joint model set, the time-dependent response beyond first order can be computed exactly for every model. [Paired projection protocol](CERTIFICATE_PROTOCOL.md)

For example, suppose a linear model perturbation $\delta$ satisfies $\lVert X\delta\rVert_2\leq\rho$ on observed features. If the paired derivative $W$ is orthogonal to the nullspace of $X$, the first-order error is bounded by

$$
\rho\sqrt{W^\mathsf{T}(X^\mathsf{T}X)^\dagger W}.
$$

To see this, write $W=X^\mathsf{T}z$ with minimum-norm $z$ and apply Cauchy–Schwarz to $z^\mathsf{T}X\delta$. A zero-count action can have low uncertainty when other actions measure the directions that matter. Components of $W$ in unmeasured directions need independent structural bounds. Longer or more sensitive plans can also require a larger nonlinear remainder. [Value-aware model learning](https://proceedings.mlr.press/v54/farahmand17a.html)

The same identification issue arises when fitting a distance between continuous observations. If an estimated covariance has a repeated eigenvalue, its associated subspace is fixed by the matrix while its individual axes can be rotated freely within that subspace. A rule that accepts individual axes can pick different distances from the same evidence. Applying the same scalar weight to equal eigenvalues defines a matrix function $f$ with $f(Q^\mathsf{T}CQ)=Q^\mathsf{T}f(C)Q$ for every orthogonal $Q$. Ridge regularization by the identity and harmonic combination of positive definite matrices preserve that transformation. The resulting directional evidence can still be weak or irrelevant to return. The complete continuation still faces a fresh gain audit. [Coordinate invariance comparison](wide_transfer/numerical_invariance_development.py)

## Measure and optimize the frontier

1. Freeze a common candidate bank and the reference. For each policy record predicted gain, the paired error budget, and its predicted exposure to absent actions. Track support, state shift, and model and policy disagreement separately.
2. Audit model discrepancies on logged trajectories that were held out of fitting. In an approximate representation, propagate a coherent correction through the candidate and reference before calibrating the dimensionless gain-to-error score. Fit the standardized error distribution on development families and evaluate on held-out families and candidate generators. A calibrated forecast in an approximate model is empirical evidence.
3. Use a fixed-policy prefix sweep to measure error accumulation. Keep the candidate bank and learned model fixed when varying search budget, and compare selected optimism with the first candidate's optimism. Include paired worlds that violate the transfer assumption while preserving the logged data.
4. Report exposure and mean gain including reference fallbacks. Report harm conditional on deployment with its denominator. Compare frontiers at the same harm limit and positive gain threshold. A planner that improves the frontier chooses the greatest defensible displacement and accounts for the gain it spends to get there.

The structural experiment uses this rule with time-uniform primitive confidence intervals in branching and a native-state interval check in damped control. The empirical transfer experiments use the same baseline-relative quantities in approximate model classes, with a different evidentiary status. [Identified planning protocol](IDENTIFIED_PROTOCOL.md) · [Calibration protocols](AUDIT_CENTER_PROTOCOL.md)

To measure how a released policy depends on decisions absent from its evidence, fix the pairs observed before release. Let $\pi_S$ follow the released policy $\pi$ until the first decision outside those pairs and use the reference continuation from that point. Under matched resets and the same response law, the policies share their history up to this first departure $\tau$. Their gain difference satisfies

$$
J(\pi)-J(\pi_S)=\Pr(\tau<T)\,\mathbb E\!\left[G_\tau^{\pi}-G_\tau^{\pi_S}\mid\tau<T\right],
$$

where $G_\tau$ is the remaining return. A high departure rate can coexist with little gain from departure. The comparison tests the contribution of these decisions to the fixed controller. An optimal policy restricted to observed pairs would answer a separate optimization question. [Matched support intervention](wide_transfer/top_spin_support_ablation.py)

## A gain certificate has an evidence horizon

At a release decision, use the histories produced by the protected experiments and account for which parts of the environment could have changed since they were run. Write $H_t$ for everything the learner can observe by release time. If two admissible worlds $M_+$ and $M_-$ give opposite signs of gain to the same controller, then any approval rule based on $H_t$ satisfies

$$
\Pr_{M_+}(\mathrm{approve}) \leq \Pr_{M_-}(\mathrm{approve})
+ \operatorname{TV}\!\left(\mathcal L_{M_+}(H_t),\mathcal L_{M_-}(H_t)\right).
$$

The inequality follows by evaluating the same decision event under the two history distributions. It also holds for randomized rules by including their independent randomization in the history. When a harmful change leaves these histories identical, the rule must spend the same approval probability in both worlds. Protected probes help when their observable consequences separate the worlds before the decision. Conditions on how long evidence stays valid matter whenever the process can change between the probe and execution.

Fresh, independently reset paired audits provide a positive gain bound within a stable regime. Expiring old certificates at a known decision boundary can force evidence for the current regime. A window that contains an unobserved change can still contain stale approvals. A deployment rule that needs to tolerate such changes requires an informative check before the consequential action, a bound on how its gain can change since the evidence was collected, or positive gain in every regime still compatible with the evidence. [Certificate renewal results](RESULTS.md#certificate-renewal-under-unannounced-change)

The same reasoning applies to repeated subplans. A productive short sequence supplies a candidate for composition. Later repetitions can visit hidden states absent from the first observed segment. The relevant evidence is whether the effect persists at the proposed repeat count. When that persistence is unresolved, an independently audited full controller can still establish improvement in the audited regime. [Repeated-subplan protocol](ONLINE_MOTIF_PROTOCOL.md)

A response change tied to a delivery can be part of a stable law for complete episodes. In that case, fresh complete policy audits still test the executed controller, including every phase change and fallback. An unannounced change to the law across resets can invalidate evidence collected earlier. The release claim depends on stability of the audited distribution of policy returns over its stated period of use. [Post-delivery probing study](RESULTS.md#exploration-after-a-productive-event)

## Protected interaction has to separate opposite gain signs

Consider two worlds with the same fallback and a single alternative that improves on fallback in one world and causes harm in the other. In the improving world, attaining 80% of oracle gain requires using the alternative with probability at least 0.80. In the harmful world, a 5% per-draw harm budget limits its use to probability at most 0.05. Before acting, the learner therefore needs history distributions whose total variation distance is at least 0.75. An exact tie in those distributions persists through every observation-based decision, regardless of how the learner represents or plans in the environment.

The same test gives a bound in units of information. Applying data processing to the binary release decision gives

$$
D_{\mathrm{KL}}(P_+(H_t)\Vert P_-(H_t))
\;\ge\;\operatorname{kl}(0.80,0.05)\;\approx\;1.91.
$$

The adaptive chain rule writes the history divergence as the expected sum of the divergences of the conditional outcomes of the actions actually chosen. History-dependent actions contribute through their outcomes because the learner applies the same selection rule to the same history in both worlds. If only protected probes distinguish the worlds and each contributes at most $\kappa$ nats, the improving world needs at least $1.91/\kappa$ such probes in expectation by release. An arbitrary-time shift can restore indistinguishability by giving two worlds identical histories up to the point when consequences diverge.

This bound motivates measuring information per charged interaction about whether gain can change sign. Generalization can reduce the cost of collecting that information when several actions or histories share the same identifiable structure. Long episodes can increase the cost even when the candidate already succeeds. In the first external panel, the frozen split audit needs five all-success trials at a 0.25 fallback and nine at a 0.50 fallback on the first attempt, after 64 reference returns. Those are best-case episode counts. The held-out study records completion of reward discovery, proposal value, and actual audit sample counts separately so the evidence budget can be distinguished from an inability to find a candidate. [External panel protocol](WIDE_TRANSFER_PANEL.md)

The planning objective can also suppress useful delayed decisions even when the model is correct. In an exact chain with a unit reward only on step $h$, the frozen planning discount assigns it value $0.995^{h-1}$. A 0.25 immediate fallback wins the discounted comparison from step 278 onward despite losing the undiscounted comparison. Repeated support shrinkage compounds this effect by attenuating credit at each visited transition. Stage-wise evaluation of candidate returns can expose a planning shortfall separately from evidence scarcity or unobserved change.

## Silent reversals impose an exposure floor

Suppose a change reverses the gain of every frozen improving controller, and the histories in the changed and stationary worlds coincide until the first consequential action. For each possible switch time, check whether a positive stationary certificate is being exercised at that time. The two worlds take the same pre-consequence decision, so this event implies exposure of a harmful policy under the reversed objective. For a clock uniform on a window $W$, the resulting lower bound under the panel's expected-return harm definition is

$$
\Pr(\text{harmful exposure})\;\ge\;
\mathbb E\!\left[\frac{1}{|W|}\sum_{t\in W}
\mathbf{1}\{\text{a positive stationary certificate is active at }t\}\right].
$$

A detector triggered by terminal feedback can reduce future exposure. To protect the first affected decision while retaining deployments, the learner needs gain that survives both objectives or evidence that separates them before their consequences. The matched Kuhn schedules occupied 63.45% of the registered switch window with positive stationary certificates. The 158 sampled switches strictly inside those leases all had confirmed harm. All 160 harmful draws traced to proofs issued before the switch. [Matched objective-reversal replay](https://github.com/phierhager/rl-generalization/actions/runs/47669433429/artifacts/15996555744)

In this paired class, attaining 80% of oracle improvement averaged over the same possible release times requires positive decisions on at least 80% of those times. The exposure bound turns that requirement into at least 80% harm under an indistinguishable reversal. This gives a feasibility condition for continual gains at a 5% harm limit under hidden changes.

## Explore the histories that can change the decision

Consider a delayed binary choice where every successful approach uses the same actions and the right answer depends on a cue at reset. At the final choice the current observation and previous actions are identical across the two cues. A policy that forgets the cue can achieve at most half the terminal reward. Keeping the cue makes the right action expressible. Learning both conditional effects also requires protected trials that vary the final action within the cue groups. With the same compact exploration data, carrying the cue only in planning raised return from 0.493 to 0.696. Carrying it in both exploration and planning reached 1.0 in the diagnostic fixture. [Matched history development workflow](https://github.com/phierhager/rl-generalization/actions/runs/47670115903)

Rich exploration and compact policies can complement each other when a full history is too sparse for reliable planning. In native MiniGrid Memory, using the initial observation to direct experiments increased the compact planner's independent return from 0.377 to 0.431 and yielded seven certificates instead of five. Keeping that entire observation in the policy table yielded zero certificates. The third panel uses a compact controller as backoff where the anchored policy lacks observations of its chosen action. Fresh return audits test the resulting complete policies. [Third learner freeze](WIDE_TRANSFER_TYPED_FREEZE.md)

## Spend probes on disagreements about gain

For a fixed controller and a finite model set, compare each pair of models that disagree on whether its gain is positive. Let $P_q^M$ be the observation law for protected probe $q$ in world $M$. For a fixed sequence of independent reset probes, the Hellinger affinities of separate outcomes multiply. If that sequence contains $n_q$ probes of each kind, the chance under $M$ that the pairwise likelihood comparison favors $M'$ is bounded by

$$
\prod_q \left(1-H^2(P_q^M,P_q^{M'})\right)^{n_q}
\;\le\; \exp\!\left(-\sum_q n_q H^2(P_q^M,P_q^{M'})\right).
$$

Allocating interaction time to maximize the minimum accumulated separation across opposite-gain pairs is a linear program with fixed probe costs. Every such pair must be distinguishable by some protected probe for the minimum to be positive. Multiple models can remain compatible after all surviving models agree on the decision. A fresh return audit can then test the resulting policy using stability of the current return law as its assumption.

On frozen Kuhn controllers, the maximin design reduced the median cost of correctly detecting a reversal from 19 to 18 interactions. It matched the two-model probe in this experiment. Under the unmodeled reward law, it inferred positive gain in 111 of 256 draws. The independent return audit produced one harmful approval under its 2.5% test. The two stages address different failure modes and both contribute to the recorded error. [Probe-design development artifact](https://github.com/phierhager/rl-generalization/actions/runs/47672696255/artifacts/15997237371)

For a finite set of stable worlds, this gives a necessary and sufficient identification condition for the sign of a fixed controller's gain. Group worlds by whether all allowed protected probes have the same outcome laws. A uniform decision rule can identify whether the gain is positive with arbitrarily small error exactly when that answer is constant within each group.

For necessity, a pair in the same group produces identical probe histories, including when a learner chooses probes adaptively. Opposite gain signs then require different answers from the same evidence. For sufficiency, choose one protected probe and event with different probabilities for each opposite-sign pair. There are finitely many such events and their minimum probability gap $\delta$ is positive. Repeat each probe $n$ times. With probability at least $1-2L\exp(-2n\delta^2/9)$, all $L$ event frequencies are within $\delta/3$ of the true model. Keep every model whose probabilities are within $\delta/3$ of the measured frequencies. All surviving models then agree on the gain sign. The result quantifies when accurate decisions are possible under a finite, current set of counterfactual alternatives. Choice of probes and representation can reduce the interaction cost of reaching that decision.

## Transport the controller through an identified action change

Let $m$ map an old action to its new ID. Suppose the old and new environments have the same reset observation law, and at every history reachable by a controller, action $a$ and its image $m(a)$ have the same conditional law for the next observation, reward and termination. Translating every issued action through $m$ and writing its old ID into the controller's history then preserves the trajectory return law. This follows by induction on the history. The claim only needs this agreement along the executed controller.

Protected one-step responses can identify a candidate assignment. Those responses measure reset histories and can agree even if the consequences diverge later. Independent return audits test the transported controller as a whole in the current law. In the Pendulum and Goofspiel replays the same assignment procedure recovered approvals after action meanings changed. In several controls, fixed probe samples delayed or displaced a successful audit of the incumbent. [Action response repair development](RESULTS.md#repairing-action-meanings-with-protected-response-probes)

For approximate agreement, let $e_t(h)$ bound the total variation between the two next-outcome laws at history $h$ under the old action and its proposed image. Let $e_0$ bound the reset discrepancy and let $e_b$ bound the change in the reference return. For unit-bounded return, the transported gain is at least

$$
G_{\rm old} - e_b - e_0 - \sum_t \mathbb E_{h\sim P^\pi_{\rm old,t}}[e_t(h)].
$$

Couple the reset observations and next outcomes whenever the histories still agree. The probability of a disagreement before termination is at most the sum of the expected discrepancies along the old controller. A disagreement can cost at most one unit of return. This shows how two plausible assignments can both preserve gain within tolerance even when the data leave their exact IDs unresolved. It also exposes a missing assumption when probes cover only reset histories. The staged Goofspiel assignments agreed on 23 of 23 action-change draws and recovered 20 controllers. In Pendulum, requiring exact agreement reduced recovery from nine to zero on 24 disjoint draws. [Staged repair comparison](RESULTS.md#repairing-action-meanings-with-protected-response-probes)

## The rate of observable breaches limits self-validation

Consider a true outcome floor and a false declaration that agrees with it until a protected probe reveals a breach. Suppose each such probe independently reveals the breach with probability $\epsilon$ under the false declaration, and the learner can make at most $n$ probes before approval. If the approval probability under the true floor is $p$, the false declaration produces the same approval history with probability at least $p(1-\epsilon)^n$. Couple both worlds on the common observations and require every probe used on a benign approval history to avoid the breach. This argument covers adaptive allocation of the $n$ probes.

When a false approval can cause harm, attaining 80% approvals in the true world and at most 5% false approvals requires $n\geq\lceil\log(0.05/0.80)/\log(1-\epsilon)\rceil$. A breach observable on 5% of probes requires at least 55 probes. At 1% it requires at least 276. When the evidence can expire before deployment, the count only applies to probes that still describe the current law. [Outcome-envelope protocol](WIDE_TRANSFER_ENVELOPE_PANEL.md) · [Evidence horizon](#a-gain-certificate-has-an-evidence-horizon)

For a fixed payout $b$, expected gain equals the expected positive excess $\mathbb E[(R-b)_+]$ minus expected shortfall. If a violation costs at most $c$ and its probability is at most $u$, the shortfall is at most $cu$. A positive lower bound on excess minus $cu$ certifies mean improvement under the law that supplied those bounds. A small potential gain demands correspondingly strong evidence about even rare losses. The stable-breach diagnostic makes this trade-off exact and repeats it when the breach begins after the evidence expires. [Rare-breach diagnostic](RESULTS.md#stress-test-with-rare-failures-of-a-declared-floor)

## A local continuation bound can protect a nonterminal decision

Let $B_t(h)$ be a bounded continuation value, with $B_T=0$. Require $B_0$ to upper-bound the reference return and permit an action only when every currently admissible response law satisfies

$$
\mathbb E[r_t+B_{t+1}(H_{t+1})\mid H_t=h,A_t=a]\ \geq\ B_t(h).
$$

Summing the conditional inequalities gives $J(\pi)\geq B_0$. If the inequality holds for each possible outcome, it also gives a trajectory-wise lower bound. The deadline guard is the special case with $B_t$ equal to the fixed retreat payout at every live decision. An environment with nonterminal rewards can preserve the same guarantee using a continuation bound that depends on what the policy did and observed. A continuation bound that remains valid under the allowed changes can protect without identifying each new transition law. Its conditions still need to cover the histories on which the released policy acts. [Guarded learner](WIDE_TRANSFER_ENVELOPE_FREEZE.md)

A valid outcome floor also changes the statistical test. If the reference pays $b$ deterministically and the guarded candidate always returns at least $b$, its observed excess $(R-b)/(1-b)$ lies in $[0,1]$. A time-uniform lower bound on this excess directly gives a lower bound on improvement. Under the null of zero improvement, positive excess is impossible. A fresh positive observation resolves that null under the floor and current-law assumptions, while certifying a substantial gain still requires enough repeated positive excess. A rare breach can invalidate those assumptions and needs separate evidence. [Outcome-envelope falsifiability](#the-rate-of-observable-breaches-limits-self-validation)

## The attainable gain depends on common decisions across indistinguishable worlds

For a finite bank of complete controllers including retreat, let $G_M(\pi)$ denote gain over retreat and $G_M^*=\max_\pi G_M(\pi)$ denote the best gain in the bank. Consider a class of current worlds with the same observable distribution under every protected experiment. Any learner releasing a controller from protected histories has the same release distribution $q$ in every world in that class, including when its probes are adaptive. For a class with positive oracle gain in at least one world, the best guaranteed oracle fraction at harm limit $\alpha$ is the optimum of

$$
\begin{aligned}
\max_{q,f}\quad&f \\
\text{subject to}\quad&\sum_\pi q_\pi G_M(\pi) \ge fG_M^* &&\text{for every }M\text{ with }G_M^*>0,\\
&\sum_{\pi:G_M(\pi)<0}q_\pi \le \alpha &&\text{for every }M,\\
&q_\pi\ge0,\qquad\sum_\pi q_\pi=1.&&
\end{aligned}
$$

For a conditional harm limit, also require $\sum_{\pi:G_M(\pi)<0}q_\pi\le\alpha(1-q_b)$, where $q_b$ is the retreat probability. When the class is known, its optimal mixture realizes the bound. Repeated protected resets can identify a stable class with error approaching zero when classes have different probe laws. Reserving part of the harm budget for identification error yields a finite-sample unconditional guarantee. With positive release probability and slack in the conditional cap, sufficiently small classification error also preserves that cap. [Protected experiment design](wide_transfer/gain_sign_design.py)

Write $s>0$ for the release probability and $r$ for harm conditional on release under the correct class. Take $\delta$ as an upper bound on class identification error. An error may issue a harmful release with probability one, while correct identification contributes at least $(1-\delta)s$ to total release probability. It follows that conditional harm is at most $r+\delta/((1-\delta)s)$. A slack of $\epsilon=\alpha-r>0$ covers the identification error if $\delta\le\epsilon s/(1+\epsilon s)$. For a release rate of 20% and one percentage point of slack, the bound permits an identification error of 0.1996%. This makes the cost of checking a class depend on how often its decisions can be used.

For two indistinguishable worlds, take two nonretreat policies with normalized gains $(1,-1/2)$ and $(-1/2,1)$ across the two worlds. At 5% unconditional harm, both probabilities of use are bounded by 0.05. The best worst-case normalized gain is 0.025, attained by using each policy with probability 0.05. A 5% conditional harm cap forces retreat in both worlds. A protected experiment that distinguishes them can support class-specific policies approaching full gain.

Agreement about the sign of improvement can leave a low oracle frontier. Suppose three indistinguishable worlds each have two optimal controllers and give zero gain to the third. The excluded controller differs in every world. Every pair of worlds shares an optimal controller, and every controller is safe. Since the learner must choose one distribution for all three worlds, one world places at least a third of its mass on a zero-gain controller. The best common distribution is uniform and achieves only two thirds of oracle gain. This is a separate barrier from detecting harmful extrapolation.

## Feasible controls can establish a gap to the oracle

Normalize gain by the distance from the reference payout to the reward ceiling. Let $U_L$ be a simultaneous upper confidence bound on the learner's normalized gain and $L_W>0$ a simultaneous lower bound for a feasible controller evaluated on independent draws of the same regime. The comparison oracle must have access to the information and decisions used by that controller. The attainable optimal gain is at least the gain of that controller, so the learner attains at most $U_L/L_W$ of the optimal gain on the joint confidence event. A ratio below 0.80 establishes a gap to the target even when the exact optimal return is unknown. A weak feasible controller can leave the ratio unresolved. The sixth-panel diagnostic uses one-sided bounded-mean and binomial bounds and spends its family-wise error budget over both bounds in every matched cell. [Diagnostic implementation](wide_transfer/oracle_gap.py) · [Native-state comparisons](RESULTS.md#native-state-comparisons-for-the-sixth-panel)

## Detect departures in the consequences that support a gain

For a fixed controller and a fixed continuation estimate, compare the predicted return from a supported action with the realized reward plus estimated continuation. A shortfall is relevant to improvement when the forecast action was expected to beat retreat. This yields a monitoring score even if the simulator dynamics used to construct the estimate are misspecified. The monitor needs calibration on independent trajectories under the law whose certificate it checks.

For independent identically distributed episode scores, insertion ranks with independent random tie resolution are sequentially independent and uniform over the possible ranks. Randomizing within a rank gives a uniform upper-tail probability $p_t$. The factor $1/(2\sqrt{p_t})$ has mean one under this stable-law null. A mixture of products starting at every candidate change time, with weight $1/[s(s+1)]$ at time $s$, therefore makes the probability of ever crossing 20 at most 5%. This controls false alarms for the fixed score and policy while the calibration law persists. Whether the score detects a specific change depends on its observability and effect on the selected controller. [Directional monitoring comparison](wide_transfer/directional_monitor_development.py)

A controller can use both return and continuation evidence with a common false-alarm budget. Raise an alarm when either of the two rank processes crosses 40. Each stream has at most a 2.5% crossing probability under its stable null, so the joint rule has at most a 5% crossing probability even though both scores use the same trajectories.

An incorrect one-step prediction invalidates that continuation. An episode controller can respond by retreating or by finding a new continuation from the current observation. The response becomes part of the controller evaluated by a fresh gain audit. When an applicable pathwise floor protects every checked action, such an audit can include episodes where individual forecasts failed. A frequency or return change can still invalidate the release. The full-policy gain bound accounts for how often local corrections succeed and how often they lead to retreat. [Guarded replanning comparison](wide_transfer/local_replan_development.py)

For a path of length $d$ that aborts on its first forecast error, the probability of executing the whole predicted path is $\prod_{t=1}^d(1-q_t)$, where $q_t$ is the error probability conditional on the previous predictions holding. A controller that can plan again from each observed state has a different limitation. Suppose its remaining distance starts at $d$, decreases by at least one on a correct response, and increases by at most $c$ on an error. If the conditional chance of an error at each live step is at most $q$, then after $H\ge d$ decisions,

$$
\Pr(\text{goal unfinished})
\le \Pr\!\left\{\mathrm{Binomial}(H,q) > \left\lfloor\frac{H-d}{1+c}\right\rfloor\right\}.
$$

On an unfinished path the elapsed actions would otherwise have reduced distance by at least $H$ from its initial value. Each error can erase at most $1+c$ of that reduction. Independent uniforms can couple the error indicators with Bernoulli draws of rate $q$ because the bound holds conditional on every live history. This makes the amount of correctable drift and time available for repair measurable. Applying the bound requires a verified notion of progress on the states the replanner can reach. [Exact TopSpin comparison](RESULTS.md#full-state-gain-bounds-for-the-topspin-companion)

## Audit a deviation where it can change an action

If two controllers share every action until a fixed trigger, they reach that trigger with the same probability $p$ under the same law. On trajectories where the trigger never occurs they have equal return distributions. The gain between them is therefore $p$ times the difference in expected return conditional on reaching the trigger. When $p>0$, fresh comparisons among triggered episodes can identify the sign of the improvement without mixing it with episodes on which the edit cannot act. Estimating the unconditional magnitude also requires estimating reach probability. The comparison remains conditional on the evidence law, and a rare trigger still costs interaction to reach. [Triggered audit comparison](wide_transfer/triggered_audit_development.py)

## Identify predictions before identifying whole action transforms

For a public categorical array, one testable hypothesis is that an action permutes its cell positions. An observed action response rules out every source-to-destination edge whose cell values disagree. A surviving perfect matching represents a compatible transform. The edges that can appear in any perfect matching follow from alternating cycles around one matching. A new board has a unique predicted successor exactly when all feasible source positions for each destination hold the same value on that board. This can hold even when the transform itself remains ambiguous.

Unique successors compose along a plan while the hypothesis remains applicable. Independent response checks can rule out the hypothesis by eliminating all matchings. A deployed candidate still needs a current gain certificate and a way to retreat after an unexpected response. This gives separate measurements for identification of the action transform, identification of its consequence on a new observation, and actual gain along the selected plan. [Permutations and ambiguity](wide_transfer/spatial_permutation.py) · [Development comparison](wide_transfer/spatial_permutation_development.py)

Under a stable permutation, a protected probe rules out a wrong source edge when that source and the actual source carry different observed values. If the probe law separates them with conditional probability at least $\delta$ on every trial, the wrong edge survives $n$ probes with probability at most $(1-\delta)^n$. A union bound over $K$ edges therefore controls the chance of any surviving false edge by $K\exp(-n\delta)$. The relevant set can be restricted to edges capable of changing the planned successor boards when the restriction is fixed independently of those probes. Edges with zero separation probability retain their observational ambiguity under that probe law.

## Track expected responses and unexplained responses independently

An action can stochastically select among reusable transition effects. Fit a modal effect for each command from independent discovery folds. Then check on separate trials how often the command has its nominal effect and how often the realized state lies in the set of checked successors. A bounded chance of a known alternative permits replanning from the realized observation. An unexplained response invalidates the plan. A shift in the frequencies of known responses can also invalidate the old certificate, so return and response-frequency checks remain relevant. [Stochastic response diagnostic](wide_transfer/stochastic_composition_development.py)

For a pure permutation observed with contamination probability at most $\epsilon$, consider a correct source and a competing source for one destination. If the uncontaminated probe law separates their values with probability at least $\delta$, the expected difference of their matching scores is at least $(1-\epsilon)\delta-\epsilon$. A positive lower bound gives a directional signal for fitting the modal effect even when exact consistency fails. This signal is specific to the probe contexts. Independent return audits still evaluate the composed policy and its frequency of fallback under the current regime.

## Use conserved quantities to identify hidden decisions

Suppose observations reveal some categorical cell values, a protected experiment has identified a conserved label inventory, and each eligible move has an identified permutation. With the inventory as the initial constraint, the possible boards are the assignments of the remaining label counts to the hidden cells that agree with the observations so far. Push these assignments through the applied permutation and intersect the result with the next observation. Positions whose value is known stay known under the permutation until contradictory evidence invalidates the class. With a single remaining label, the inventory supplies its value at every unresolved position.

A protected move can expose a hidden position whose value would change a later decision. If every legal probe leaves two different completions observationally equivalent, continuation from their common evidence needs a decision that works in both. The learned inventory, prediction checks, and gain audit give separate opportunities to falsify the assumptions used by a released policy. [Latent observation diagnostic](wide_transfer/latent_observation_development.py)

With a fixed sensor mask and exact permutations, draw an edge from each source cell to the destination it reaches under an eligible move. The shortest path to a visible cell gives the minimum number of moves needed to observe that hidden value directly. An unreachable cell can still be inferred from the conserved inventory. This separates evidence obtainable through interaction from evidence supplied by the assumed structure.
