# Candidate-level counterfactual error budget

## Question

Does error measured in units of predicted improvement transfer across environments? The prior confirmatory run found that harm classifiers predicted a zero frontier in every family. In its branching audit, every candidate with positive nominal gain improved, so this run tests whether an interpretable model-error scale retains a signal that the classifiers missed. Keep the existing benchmarks, reference policies, and unspaced candidate generators. [Prior held-out results](RESULTS.md)

## Paired projection

For a candidate and its reference, compute occupancy at every time in the nominal model and the corresponding nominal continuation values. For each state and action, sum occupancy differences into the reward derivative (W_r) and occupancy-weighted continuation differences into the kernel derivative (W_P). Use normalized rewards in the derivatives. Both derivatives are zero for an identical policy pair. Summing over time before taking magnitudes respects persistent errors in shared model parameters.

For a coherent model change (m), let (p_m=\langle W_r,\delta r_m\rangle+\langle W_P,\delta P_m\rangle). In the finite joint model set, use the budget

$$
U_{\mathrm{coherent}}=\max_m\left(|p_m|+|G_m-\widehat G-p_m|\right).
$$

Here (G_m=J_m(\pi)-J_m(b)) uses the **same model for both policies**. The second term accounts for the nonlinear occupancy and continuation response. The budget upper-bounds \(|G_m-\widehat G|\) for every member, and hence for the true model whenever the registered model set covers it. If the set is empty, use the full return-range bound. A positive \(\widehat G-U\) gives conditional improvement under model-set coverage. Empirical harm conditional on deployment is measured separately.

For the continuous tasks, reserve one-quarter of whole trajectories in each logged context before fitting. At each prototype and action bin, estimate a signed reward and successor-distribution correction from the audit trajectories, with source observations weighted by 0.25 and corrections shrunk by (n/(n+4)), where (n) is the weighted number of distinct episodes. Use the paired projection of that correction and an unresolved-error term weighted by \(|W_r|\) for reward and the span of (W_P) for transition total variation. Set the transition radius to \(\min(1,\sqrt{2/(n+1)})\) and the reward radius to the clipped sum of the reward standard error and (1/(n+1)). A missing audit cell has the full row radius. Use the maximum of the coherent budget and the absolute audit bias plus unresolved error, capped by the known return range. These radii are empirical scales in the approximate continuous representation. Use only the coherent budget for branching, where the known shared-primitive model supplies the structural evidence.

The signed score is (\widehat G/\max(U,10^{-6})). Its reciprocal is the uncertainty-to-gain ratio for positive predicted gain. Compare it to the coherent-only score, coverage, disagreement, and the previous joint-margin classifier.

## Frozen evaluation

- Use 64 new controlled development draws beginning at seed `81000` and 256 new held-out draws beginning at `91000` in each controlled family. Preserve the existing four development and 16 held-out Minari cohorts and use fresh reset seeds starting at `122000` and `132000`. Treat the public evaluation as a replication conditional on the same corpus. Train all methods on the same fitting trajectories after reserving the audit trajectories.
- Preserve the registered budget grid, horizon and lookahead sweep, and nested search sizes `1, 8, 32`. Measure absolute-error bound coverage, harmful acceptances, Brier score, and the nonlinear remainder separately in these controls, including the same-log structural shift. The main method comparison uses the unchanged unspaced model and value candidate banks. A single additional selector ranks the existing model candidates by \(\widehat G-U\) and deploys above the same 0.005 gain threshold.
- Fit the risk mapping with a weighted empirical distribution of signed optimism (Z=(\widehat G-G)/\max(U,10^{-6})) on audited development candidates from other families. Give families equal weight, then draws equal weight within family and candidates equal weight within draw. Predict harm from the tail above (\widehat G/U), with half an effective draw of smoothing on each side. Predict gain by averaging the range-clipped return corrections under the same distribution and predict exposure by nominal occupancy. Exclude the evaluated generator for the generator transfer test. Rerun the legacy classifiers on the same fresh candidates. Hash settings, policies, and predictions before exposing held-out returns.

## Criteria

The primary predictor must predict a nonzero frontier where a nonzero held-out frontier is observed, improve both family-weighted absolute calibration bias and frontier mean absolute error by at least 10% over the best legacy predictor, and match or improve the best legacy Brier score. Also report coherent-only ablations and calibration by family, generator, horizon, and search budget. For frontier advancement, retain the previous simultaneous bounds and require an extension of 0.10 unsupported mass in each controlled family at the same 5% harm limit and positive gain. The public rare-action result remains separate. Report shortfalls and false certificates under violated assumptions. [Confirmatory inference rules](CONFIRMATORY_PROTOCOL.md)

The value-weighted error projection builds on value-aware model learning and model–Bellman discrepancy. This test centers it on baseline-relative candidate errors and measures transfer of its normalization. [Value-Aware Loss](https://proceedings.mlr.press/v54/farahmand17a.html) · [Model-Bellman Inconsistency](https://proceedings.mlr.press/v202/sun23q.html)
