# Credit the randomized decision that binds subsequent commands

In the repeated-history logger, the first visit to a public reading pair draws a command and later visits reuse it. Consider a supported policy change that exponentially tilts each first assignment by a predictable score \(g_t(h,a)\). Let \(I_t\) indicate the first visit to that pair along the trajectory. For an episode ending with outcome \(Y\), the score for the change is

\[
S_\eta = \sum_t I_t\left(g_t(H_t,A_t)-\mathbb E_{\pi_\eta}[g_t(H_t,A)\mid H_t,I_t=1]\right),
\qquad J'(\eta)=\mathbb E_{\pi_\eta}[Y S_\eta].
\]

The action likelihood on a path includes a probability factor for each new binding. Later visits inherit the binding with probability one. The same score identifies the derivative of any bounded trajectory outcome, including a harm indicator. Centered first-assignment scores form martingale differences under the tilted logger. If at most \(K\) bindings can use a nonconstant score and its action span is at most \(r\), the uniform curvature budget for a bounded outcome is \(Kr^2/4\). This holds when earlier actions determine which keys will occur next. The directional gain and risk certificate uses this curvature and independently estimated payoff and harm slopes. [Directional bounds](OFFLINE_DIRECTIONAL_TILT_CERTIFICATE.md)

## Exact sign reversal from counting repeated commands

In a two-context fixture, draw one command \(A\in\{-1,1\}\) uniformly. An independent hidden context determines how often the command repeats and affects terminal gain and harm. For one context, the positive command repeats for \(H\) visits with mean gain 0.20 and harm probability 0.055. It has one visit in the other context, with mean gain 0.98 and harm 0.005. The negative command has one visit in the first context with gain 0.40 and harm 0.065. It repeats for \(H\) visits in the second context with gain 0.60 and harm 0.015. All quantities follow from the four equiprobable action-context combinations.

Tilting the actual assignment toward the positive command has gain slope +0.045 and harm slope −0.005 at the source. Counting every inherited command as a fresh randomized action gives gain score \(0.145-0.10H\) and harm score \(0.01H-0.015\). Both apparent directions reverse for every \(H\ge2\). Across 128 possible visits the exact slope calculation still uses one randomized assignment. With the population moments and the common 5% harm cap, the finite-step guarantee is +0.101 gain points and 3.58% harm. The actual tilted policy earns +0.202 points with 3.48% harm. [Exact fixture](wide_transfer/repeated-assignment-credit.csv) · [Reproduction](wide_transfer/repeated_assignment_credit.py)

The companion fitting code keeps the existing history features and ridge regularization. It constructs each episode contrast at the first random assignment to a reading pair. Its four exact checks recover the positive direction, while the conventional repeated-action fit selects the negative direction. The code checks that the subsequent commands agree with each recorded binding. [Engineering prototype](wide_transfer/first_assignment_return_fit.py)

This fixture shows how repeated commands can distort credit when the command changes how often its binding is reused. A learner can estimate the effect of reweighting supported assignments without identifying the environment model. A controller that changes commands on repeated visits can leave this logging law’s support. Its action changes require their own evidence, as in the protected path comparisons. [Measured path support](WIDE_TRANSFER_LOCAL_SCOPE_REPLICATED_READING_SUPPORT_RESULTS.md#which-trained-paths-went-beyond-the-loggers-action-support)
