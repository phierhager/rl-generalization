# Decision-relevant evidence for reliable policy improvement

A policy can reuse evidence at a new raw observation when it has checked the relationship between that observation and a decision state whose action effects and payoff directions were identified. It still needs evidence for the complete candidate's gain and risk under its operating scope. These requirements separate state reconstruction, terminal credit, and deployment safety. The phase-control engineering case makes the separation measurable. [Checked state discovery and scope](OFFLINE_CHECKED_CYCLIC_READOUT.md)

## Baseline-relative error budget

For a finite horizon, let \(M\) denote a possible environment, \(\widehat M\) a nominal model, and \(\widehat V^\gamma_t\) the value of a frozen policy \(\gamma\) in the nominal model. States can denote full public histories. With a common reset distribution, writing \(d^\gamma_{M,t}\) for the actual history–action occupancy gives the identity

\[
J_M(\gamma)-J_{\widehat M}(\gamma)
=\sum_{t=0}^{H-1}\mathbb E_{d^\gamma_{M,t}}
\left[r_M-\widehat r+(P_M-\widehat P)\widehat V^\gamma_{t+1}\right].
\]

Subtracting the expression for the reference \(b\) produces the directions relevant to the candidate's advantage. Reward errors enter with the difference of the two occupancies. Transition errors enter through both occupancies and the downstream values of the respective policies. A different reset distribution adds a difference in expected initial value. For one decision, a bound of total variation times the span of the next value function shows why a poorly predicted feature can be irrelevant to a particular policy and a rare transition can dominate its gain. [Projected trajectory certificates](wide_transfer/projected_trajectory_certificate.py)

For a compatible set of environments \(\mathcal C\), let \(\widehat\Delta=J_{\widehat M}(\pi)-J_{\widehat M}(b)\) and define the one-sided error budget

\[
U_\Delta(\pi)=\max\left\{0,\;\sup_{M\in\mathcal C}\left[\widehat\Delta-\bigl(J_M(\pi)-J_M(b)\bigr)\right]\right\}.
\]

Positive nominal gain with \(U_\Delta/\widehat\Delta<1\) gives a positive lower gain bound over \(\mathcal C\). The evidence must identify the contrast directions and support the restrictions used to define \(\mathcal C\). Policy search and longer planning horizons change those directions through occupancy and value sensitivity. Independent evaluation after search or a simultaneous bound over the searched candidates is needed for a release claim. [Original held-out predictor comparison](RESULTS.md)

## A distinct harm condition

When compatible environments agree up to entry into an unchecked set of decision directions, the probability of first reaching that set upper-bounds the extra risk it can introduce. Within-scope harm and risk from crossing the scope boundary require separate evidence. The phase state guard used unseen raw reading–command pairs at 11.62% of decisions. A single harmful effect on the most frequently reached such pair would cause harm in 13.25% of deployed episodes and preserve the finite training log's likelihood. The recurrence of projected states explains the benign gain. Independent pressure evidence or an attested scope is required for the harm bound. [First-visit analysis and exact value](OFFLINE_CHECKED_CYCLIC_READOUT.md)

## What the existing experiments locate

| Question | Result | Implication for the next comparison |
| --- | --- | --- |
| Does the raw-reading guard permit near-oracle behavior? | The exact protected phase limit was about 80%, even with the known law. | Measure feasible gain under the guard before attributing failure to reward learning. |
| Does retaining actions resolve the missing state? | Packet terminal gain increased by 24.45 points. Phase teacher and terminal gains barely moved. | Test effect of state reconstruction separately from a richer history buffer. |
| Does a compact state make terminal credit useful? | The supplied phase coordinates raised terminal gain from 43.32% to 74.88%. The teacher matched the guarded witness at 80.26%. | A positive control separates credit estimation from missing representation. |
| Can the relevant state be discovered from observations? | On one disclosed engineering case, the learner recovered the same cyclic decision coordinates from readings and commands. Exact protected gain reached 99.10% when support was checked in that state. | Assess the learned state and the support projection prospectively on fresh draws. |
| Does a single check detect all edits? | The phase monitor detected transition and observation edits. An objective edit preserved the observed transitions and cut gain. Pre-edit reward calibration recovered detection in the engineering replay. | Validate the response law and retain an independent, current payoff audit. |

[Exact phase-reading limit](OFFLINE_PHASE_READING_GUARD_LIMIT.md) · [Verified action-history comparison](WIDE_TRANSFER_LOCAL_SCOPE_ACTION_HISTORY_RESULTS.md) · [Verified supplied-state comparison](WIDE_TRANSFER_LOCAL_SCOPE_SUPPLIED_STATE_RESULTS.md) · [State and drift engineering](OFFLINE_CHECKED_CYCLIC_READOUT.md)

For a prospective frontier estimate, score candidate-level displacement alongside the lower gain bound, conditional harm among exposed deployments, and unconditional harm. Report the fraction of histories with enough evidence to operate and the post-edit evidence that justified recovery. These measurements distinguish rare adoption, insufficient policy quality, and a missing safety bound. The latest live action-history comparison applies the same frozen rules to four new mechanisms. [Held-out registration](WIDE_TRANSFER_LIVE_ACTION_HISTORY_SCOPE_TRANSFER_EXTERNAL.md)

## Align protected trials with the planned decision

An informative trial can constrain several policy-relevant payoff directions through a single terminal return. In a disclosed irreversible procurement task, a narrow quota model nominated complete stock portfolios. A wider set of bounded, monotone payoffs supplied the gain bound from recorded aggregate returns. With the common transition law supplied, directing sixteen protected resets toward whole portfolios raised the mean bound from 51.09% under repeated commands to 97.25%. The minimum increase in allowed return error that could explain gain below 80% was 15.68 points on average for those adaptive assignments. This calculation measures how strongly the acquired evidence constrains the selected return direction. The payoff model's scope and operational harm require their own checks. [Procurement comparison and sensitivity](OFFLINE_PROCUREMENT_TERMINAL_EVIDENCE.md)

The same protected trial can become more informative if its payoff direction applies in many observed contexts. In relay assignment, reward alternatives that independently permute plan values at each public descriptor require 8,622 resets for 90% mean gain even with exact payoff labels for individual lots. A supplied equivalence among crew and leg relabelings reduces that requirement to 15 resets. This gap quantifies the value of identifying transferable decision coordinates and testing when the evidence remains valid within them. [Exact complete-decision acquisition ceiling](OFFLINE_COMPLETE_DECISION_LABEL_FRONTIER.md)

An action readback can establish one part of a reused policy's semantics while leaving a payoff-relevant command unresolved. Native Cribbage's public readback identifies the first peg, and any of six reply bindings is still possible. Even with the original payoff table, robust gain is then bounded at 75.59%. A protected complete-return check can distinguish those reply bindings cheaply when the archived policy reaches the known return floor. [Reply identification and exact audit bound](OFFLINE_CRIBBAGE_REPLY_IDENTIFICATION.md)

In independently replayed relay fits, 99.08% of complete assignments were absent at their raw observations. Every reassessed physical assignment in the correct coordinates had appeared in the combined fitting evidence. Exact single-stage payoff means still gave a zero lower bound for the selected relay program under the bottleneck objective. In Cribbage, the analogous lower bound was about 41% across three laws. Directing one exact complete score query per context raised the best guaranteed mixed-policy gain above 94% in each Cribbage law. These comparisons distinguish identifying a reusable decision coordinate from identifying payoff on the complete program. [Observed displacement](WIDE_TRANSFER_COMPLETE_PROGRAM_SUPPORT.md) · [Compatible payoff bounds](OFFLINE_COMPLETE_PROGRAM_MARGINAL_BOUNDS.md)
