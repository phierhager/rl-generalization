# Native-coordinate survival as a check on transfer calibration

## Question

Signed audit correction improved calibration bias in every family relative to the legacy forecasts. The centered predictor still trailed disagreement on the public benchmark's Brier score. This replication tests whether a native-coordinate survival forecast recovers information lost by projecting dynamics to 24 fixed prototypes. It freezes the same policies and retains the same paired error scale. [Centered transfer results](RESULTS.md#signed-audit-replication)

## Forecast

For approximate models, fit linear changes in native state from standardized state and action on the fitting trajectories in the target context. Fit a single failure rule of the form absolute next-state coordinate greater than a threshold, choosing the coordinate and threshold that minimize balanced error on fitting transitions. Retain the native model only if the independent audit contains at least four terminal and four nonterminal transitions, audit balanced error is at most 5%, and the standard deviation of live and terminal rewards in fitting is at most 0.02 in each class. Estimate those two rewards from the fitting transitions. An ineligible model uses the audit-centered forecast.

Roll each frozen candidate and its reference through the same eligible native model from logged starts. Look up their existing policy actions at the resulting continuous state. Use half the original audit-centered gain and half the native survival gain as the new center of the normalized error score. The half-weight blend is fixed. Keep the error scale and out-of-family empirical error distribution procedure from the previous replication. This validation is empirical and depends on behavior represented in the audit trajectories.

Exploratory development checks identified the termination coordinate from the logs. Native linear rollouts increased harmful-candidate AUROC from 0.484 to 0.639 on those candidates. In the development calibration comparison, the half-weight blend with the original error scale also reduced calibration bias. These checks guide the hypothesis and are excluded from the new held-out evaluation.

## Confirmation

Use independent controlled development and held-out draws starting at `301000` and `311000`, with the same counts, tasks, policy budgets, and mechanisms as in the error-budget study. Keep the public development cohorts and independently repack the held-out episodes on the fixed corpus. Use the same 128 paired resets within each split, from fresh seeds starting at `242000` and `252000`. Fit all scores from logged trajectories and development outcomes. Freeze the resulting policies and forecasts before access to held-out outcomes.

Retain the audit-center prediction criteria on the new draws. At the public benchmark the native predictor must also match or improve the audit-centered Brier score and harmful-candidate AUROC. Compare directly with coverage, disagreement, joint margin, the uncentered budget, and audit centering on identical policies. Report eligibility counts and performance by family and generator. This experiment assesses forecast quality. The identified-planning experiment supplies the controlled frontier extension. [Calibration criteria](AUDIT_CENTER_PROTOCOL.md) · [Planning results](RESULTS.md#frontier-planning-under-identified-structural-models)
