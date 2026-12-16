# Prospective study of screening frozen controllers with observed returns

Post-delivery probes produced a slightly stronger candidate bank in the changed regimes and weaker selected policies. This study tests a direct way to spend limited experience on the selection decision. Savings in selection error must justify interactions taken from final certification. [Prior results](RESULTS.md#exploration-after-a-productive-event)

## Design

- Use gated routing and delayed actuator control at horizons 64 and 128 with seeds 121000–121255 per cell. Use the stationary and balanced first- or third-delivery response-change regimes from the previous study. Collect one shared stream of 2,048 protected interactions. Freeze a bank with the ordinary finite-horizon proposal, a pooled productive subplan, and a phase-dependent subplan when each exists. Deduplicate identical controllers before screening.
- Compare model ranking with a fresh return screen. The screen spends at most 768 interactions on complete paired candidate and fallback trials. Give each candidate a trial while the remaining budget can support a complete pair. Allocate further pairs to the least-sampled candidates. Select the candidate with the largest empirical gain, using the precommitted model ranking to break ties.
- Both methods have a 2,048-interaction post-fit budget. Allocate the forecast control's full allowance to confirming its first choice. Give the return-screened controller only the budget left after screening. Also score the forecast choice with that same remaining allowance to measure the cost of the budget split. Use new, independently reset complete rollouts for every positive certificate. Keep all screening evidence out of the final statistical test.

## Outcomes

Require a simultaneous one-sided lower bound of at least 0.05 for reduction in oracle-normalized selection regret in every changed-regime cell. Compare certified gain including fallback with the control that devotes its full allowance to confirmation. Report the gain lost at proposal, selection, and certification, conditional and unconditional harm bounds, screening and confirmation costs, and the rate at which usable improvements are found. Score the frozen bank with an exact oracle and compute the primary comparisons over all draws. Freeze source code and evaluation settings before collecting registered outcomes.

## Frozen implementation

- Fit the bank from the original directed probe rule with its uninformative prior. Normalize identical executable phase schedules before removing duplicates. Use the existing model forecasts and their order of ordinary, pooled, and phased proposals to resolve ties.
- Reserve enough interactions to finish a horizon-length candidate rollout, a fallback action, and both resets before starting a pair. This reservation applies even when the candidate usually terminates early. Apply the same rule to the screen and confirmation. Use separate reset streams for fitting, screening, and confirmation. Match confirmation streams across comparison arms within a draw.
- Report paired empirical Bernstein lower bounds across the four primary changed-regime cells. Apply one-sided exact binomial bounds to harm across all 24 family, horizon, regime, and method cells, allocating for both unconditional and conditional bounds. The scorer sees the frozen bank and returns after interaction. [Workflow](.github/workflows/screening.yml)
