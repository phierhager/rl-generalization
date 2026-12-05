# Replication with signed audit correction

## Question

The paired error budget met its family-weighted prediction criterion. Its calibration improved mainly in branching, and it overestimated harm in both continuous families. Test whether a signed discrepancy correction restores cross-family calibration while retaining a nonzero frontier forecast. Use the same candidate generators and comparisons. [Previous results](RESULTS.md#candidate-level-error-budget)

## Score and split

Reserve the same one-quarter trajectory audit. In the approximate models, form an audited model by adding the shrinkage-weighted signed audit shifts to the nominal reward and transition rows. This interpolates each row with its audit estimate. Compute its paired gain by propagating both policies through the corrected model over the full horizon. Use the midpoint between this gain and the nominal paired gain as the prediction center. In branching use the midpoint of the finite structural gain interval. Use the error budget scale and deployment rule from the first certificate experiment.

Apply the pooled signed-error calibration to errors relative to this center. The calibrated probability is the empirical upper tail of \((G_{\rm center}-G)/U\) above \(G_{\rm center}/U\), using the existing family and dataset weights and whole-family exclusions. Full rollout of the audited model captures nonlinear changes in occupancy that a signed first-order correction can miss. The centered score is an empirical probability forecast. The finite-model bound continues to apply to its original budget and proof assumptions. [Original error-budget protocol](CERTIFICATE_PROTOCOL.md)

Use new controlled development and held-out seeds starting at `201000` and `211000`, with 64 development and 256 held-out draws per controlled family. Preserve the four Minari development cohorts and independently repack the held-out episodes into 16 disjoint cohorts. Use 128 fresh public reset seeds per split starting at `182000` and `192000`. Treat the public replication as conditional on the fixed corpus. Use the same diagnostics for horizons, search, generator transfer, and outside-class dynamics, with the held-out data frozen before evaluation.

## Criteria

Require a nonzero forecast of a genuinely nonzero held-out frontier and at least 10% lower family-weighted frontier absolute error and calibration bias than the best legacy comparator, with Brier score no higher. Additionally require Brier score no higher than the best legacy comparator in **each** family. In both approximate families require lower absolute calibration bias and lower Brier score than the uncentered error budget on these same candidates. This evaluates the remaining transfer gap directly. Report both the original and centered scores along with the registered metrics. The frontier-extension criterion uses the separate identified-planning run.
