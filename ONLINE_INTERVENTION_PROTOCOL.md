# Registered study of interventions on productive subplans

Repetition expanded the first learner's proposal set. This study asks whether a learner can discover which actions matter by directly testing shorter versions of a productive segment. Equal experience budgets isolate the effect of replacing some ordinary exploration with those experiments. [Prior results](RESULTS.md)

## Design

- Use gated routing and delayed actuator control at horizons 64 and 128, seeds 81000–81255 per cell. Both methods have identical first 1,024 protected interactions from the original directed probe rule with an uninformative prior. Spend the next 1,024 interactions either continuing that rule or testing action deletions. Compare trajectories from disjoint engineering and registered seeds.
- Build the initial subplan archive from positive-reward returns to the observed reset landmark. Re-execute the opening action and condition on the observed response. Test untried contiguous deletions in the corresponding segment, starting with longer deletions. Preserve the opening action and the final reward-producing action. Accept a shorter segment into the archive through an observed positive return to the landmark. Use ordinary directed probes when the archive offers no untried edit. Count resets, failed edits, and safety fallback in the probe budget.
- Use the original finite-horizon proposal and the richest observed subplan as the two-candidate bank for both methods. Select with their frozen forecasts. Test the selected controller using an independent paired audit of at most 2,048 interactions in the stationary regime and, separately, after the first-delivery dynamics reversal. As in the previous study, a positive lower bound is required for approval.

## Outcomes

Require a simultaneous one-sided 95% lower confidence bound of at least 0.05 on the paired best-candidate oracle-gain lift in each family and horizon. Report actual selected gain, certified gain including fallback, protected interaction costs, edit counts and productive edits, independent audit counts, and exact conditional harm bounds. Stationary gain and all repeat-shift gains use the stationary oracle for scale. Keep the candidate search result independent of the audit by freezing the two-candidate bank first.
