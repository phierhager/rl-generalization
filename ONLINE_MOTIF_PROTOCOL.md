# Registered study of repeated subplans in unfamiliar tasks

The first online study found that its best recorded candidates recovered only 36.1% and 45.7% of oracle gain at horizon 128. This study tests whether reusing a short productive action sequence after returning to an observed landmark expands the candidate set under the same interaction budget. Fresh complete policy audits test whether the resulting improvement survives deployment. [Prior studies](RESULTS.md)

## Paired design

- Use gated routing and delayed actuator control at horizons 64 and 128 with fresh seeds 61000–61255 per cell. Collect one shared directed-probe stream for 2,048 charged interactions using the original online learner with its uninformative prior. Fit both proposal rules on that stream. Initialize their independent policy audits from matched reset streams and charge at most 2,048 additional interactions per rule.
- The control uses the original finite-horizon proposal. The augmented rule also builds one controller from observed segments that earn a positive reward and return to the episode's initial observation. It conditions on the first action's observable outcome, uses the shortest observed productive segment in each branch, and falls back on a missing or contradicted branch. Repeat the segment while the remaining horizon permits. Choose the added proposal only if its empirical forecast exceeds the original proposal's forecast.
- Evaluate both stationary dynamics and a held-out repeat shift. The shift reverses the action response after the first delivery. Protected learning data and the first delivery experience are shared with the stationary world. Each deployment regime has its own independent matched policy audit. A positive lower bound from fresh paired complete rollouts is required for either method to certify. The scorer sees latent modes and evaluates the same frozen controllers exactly.

## Outcomes

Require a simultaneous one-sided 95% lower bound of at least 0.10 for the improvement in mean oracle-normalized gain of the best frozen candidate in all four family and horizon cells. Report the actually selected candidate and the certified gain including fallback. Compare expected-return harm among deployments with a 5% simultaneous exact upper bound. Report abstention and independent audit counts in both regimes. The repeat shift is a test of whether full-controller audits catch error in a proposed repetition. Oracle-normalized gains use the stationary oracle as a common denominator for both regimes.

The GitHub Actions workflow freezes proposals and audit outcomes before exact scoring. The workflow publishes per-draw and aggregate results. Engineering and smoke runs use disjoint seeds.
