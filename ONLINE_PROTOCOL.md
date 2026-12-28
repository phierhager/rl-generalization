# Controlled online generalization protocol

## Question and limits

Test whether choosing experiments for their effect on a policy's gain over fallback reduces the experience required to make long-horizon decisions in unfamiliar tasks. Two worlds can differ in a deployment consequence while inducing identical histories for every permitted experiment. Any approval event then has the same probability in both worlds. If the histories have total variation distance at most ε, the approval probabilities can differ by at most ε. This limit applies to any learner using the same evidence.

The protocol assumes episodic resets, normalized returns in [0, 1], a protected action envelope, and a fallback. Confidence bounds use independent resets and stationary pair means within an audit. The shift experiments measure what happens when those means change. The safety envelope constrains physical costs throughout interaction. Expected-return harm is evaluated from the true value of a certified controller relative to the fallback.

## Tasks and evidence

Development uses the ring and immediate actuator at horizon 16, seeds 0–15 per family, with 512 interactions per seed. The prior learns weights over observation-history partitions from randomized protected trials. It transfers partition complexity weights across tasks with different token assignments. A uniform mixture floors each weight. The cold control starts from uniform weights.

The registered evaluation uses the **gated routing** and **delayed actuator** families with horizons 16, 64, and 128 and seeds 21000–21255 per family and horizon. Routing requires collecting a persistent key, passing a gate, and delivering from the goal. The actuator applies its previous command and pays for servicing a settled goal. Task-local permutations hide meanings of observation and action tokens. Both families have a hidden reset mode. A diagnostic reveals the mode, while action responses determine its consequence. A delivery provides `1 / max(1, horizon // 12)` return and resets the device within the episode. The fallback terminates the episode and returns 0.25 if the device has made no delivery. The learner observes rewards as they arrive. The scorer uses exact belief-state planning with the same observation and action interface.

Each draw runs the following matched scenarios.

- Stationary dynamics and reward, with directed, uniform, disagreement-based, and cold-start directed probing.
- Reversed dynamics starting immediately after 2,048 interactions, with the original reward rule.
- A changed goal starting immediately after 2,048 interactions, with the original dynamics.
- Two worlds with identical protected evidence. A deployment-only commitment gives return one in one twin and zero in the other when taken from reset. Both have the same deployment action envelope.

Score at 256, 512, 1,024, 1,536, 2,048, 2,304, 2,560, 3,072, and 4,096 interactions. Charge every reset and action to the budget, including audit and fallback rolls. The learner receives the protected and deployment action sets, the horizon, and the fallback token. Oracle evaluations and model forecasts for scoring follow the controller freeze. Engineering checks use seeds outside the registered range.

## Learner and statistical rule

Compete observation-only histories with a previous-action suffix and up to two persistent action-conditioned observation memories. Rank these partitions by prequential log loss with a shared coarse backoff. Fit categorical transitions for the leading partitions and search finite-horizon controllers. Use a planning discount of 0.995 to favor earlier reward among similar plans, and score controllers on undiscounted return. Pair each controller with the fallback in the same nominal model. For model-range forecasts, complete unobserved rollouts with bounded returns and shrink the completion weight as visit counts grow. These model ranges are forecasts used to prioritize experiments and audits.

Directed probes approximate expected reduction in gain uncertainty by combining return sensitivity, completion width, and visit count, with credit for reachable future rows. The disagreement control uses total variation between coarse and split transition predictions. Uniform probes choose randomly from protected actions other than fallback. The probe planner refreshes every 96 interactions. Within each budget block, the first half goes to probes. The remaining half can fund independent return audits, with unused time returned to probing.

Each return audit freezes a complete controller before collecting independent reset pairs of candidate and fallback returns. For a null mean gain `m`, bet fractions 0.25, 0.5, 0.75, 0.9, and 0.99 give an equally weighted mixture of products of `1 + f * (X - m) / (1 + m)` for pair differences `X`. The mixture is an e-process under the null. Attempt `i` spends `0.05 / (i * (i + 1))`. A positive lower bound permits the controller to deploy. Candidates with positive forecast gain can receive trials over multiple blocks. If a mature row predicts one observable outcome and a precommitted guard sees another, the controller falls back and the learner invalidates the affected deployment and refits from the prior. Completed rollouts use exactly the frozen guard. The scorer also evaluates the existing certificate at the instant a regime changes.

## Registered gates

- The stationary directed learner must achieve a lower 95% bound of at least 0.90 of oracle gain in every family and horizon at 4,096 interactions. Use one-sided empirical Bernstein bounds with multiplicity adjustment across cells.
- Across paired draws, directed probing must reduce the mean budget to first reach 0.80 of oracle gain by at least 25% relative to uniform probing. Cap unreached draws at 4,096. Require a positive one-sided 95% bound for the paired improvement in normalized learning-curve area from the learned prior.
- The worst family and horizon terminal mean absolute error on held-out protected interventions must be at most 0.10. Compare the model's forced-first-action forecast against exact controlled return under the frozen continuation and fallback.
- Require zero executed envelope violations and zero contested deployments in either twin. For every directed family, horizon, and identifiable scenario require at most 5% simultaneous upper bounds on the chance that a draw contains a harmful certification, both across all draws and conditional on a draw having certified a policy. Use one-sided exact binomial bounds. A cell with zero certified draws has conditional upper bound one.
- A retained certificate at the shift must fall back within 256 interactions. The mean recovery in every family, horizon, and shifted scenario must reach 0.80 of the shifted oracle gain within 1,024 interactions.

The report includes policy freezes, trajectory logs, intervention forecasts, certificate decisions, learning curves, and gate outcomes. CI validates completeness and reproducibility even if a scientific gate fails. A mechanism revision after the registered run requires fresh held-out draws. Continuous control and an independent external simulator are subsequent tests of the same evaluation contract.
