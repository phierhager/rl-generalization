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

## Measure and optimize the frontier

1. Freeze a common candidate bank and the reference. For each policy record predicted gain, the paired error budget, and its predicted exposure to absent actions. Track support, state shift, and model and policy disagreement separately.
2. Audit model discrepancies on logged trajectories that were held out of fitting. In an approximate representation, propagate a coherent correction through the candidate and reference before calibrating the dimensionless gain-to-error score. Fit the standardized error distribution on development families and evaluate on held-out families and candidate generators. A calibrated forecast in an approximate model is empirical evidence.
3. Use a fixed-policy prefix sweep to measure error accumulation. Keep the candidate bank and learned model fixed when varying search budget, and compare selected optimism with the first candidate's optimism. Include paired worlds that violate the transfer assumption while preserving the logged data.
4. Report exposure and mean gain including reference fallbacks. Report harm conditional on deployment with its denominator. Compare frontiers at the same harm limit and positive gain threshold. A planner that improves the frontier chooses the greatest defensible displacement and accounts for the gain it spends to get there.

The structural experiment uses this rule with time-uniform primitive confidence intervals in branching and a native-state interval check in damped control. The empirical transfer experiments use the same baseline-relative quantities in approximate model classes, with a different evidentiary status. [Identified planning protocol](IDENTIFIED_PROTOCOL.md) · [Calibration protocols](AUDIT_CENTER_PROTOCOL.md)
