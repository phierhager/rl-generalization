# Compare shared evaluation of a wider event bank

The high-sample replay found 2.52–4.40 oracle percentage points of additional dynamics gain in a wider event bank. It used about 1,400–1,600 protected candidate resets for each repair. This test gives the same class a single shared log of 48 complete protected resets. [High-sample replay](WIDE_TRANSFER_EVENT_BANK_QUALITY_DEVELOPMENT.md)

Keep the learned early and later feedback controllers. Draw an incumbent or one routed event policy from a known mixture on every reset. A candidate can reuse a trajectory only when replaying the complete observation history yields every executed command. Its compatible trajectories receive inverse weights equal to the reciprocal of the total probability assigned to all compatible policies. The estimated gain difference gives zero contribution to trajectories shared by both policies. Each candidate needs complete trajectories that differ in both directions, an effective sample size of at least 12, and zero observed raw losses on its compatible traces before it can replace the incumbent. This stage proposes a policy for an independent complete audit. [Implementation](wide_transfer/shared_event_bank_development.py)

Use 20 other strided disclosed identities for each family and law. Compare the incumbent with the maximum gain estimate and with the maximum gain estimate minus one estimated standard error. Use the same recorded trajectories for the two rankings. Refit the guard, audit the selected complete policy on fresh resets, and measure its return on a separate matched evaluation. The point forecast comparison evaluates the underlying proposal before fitting the guard, using 48 independent resets per policy. [Per-law cells](wide_transfer/shared-event-bank-development.csv)

| Dynamics family | Forecast on point-selected changes | Independent change | Incumbent gain share | Point-ranked gain share | Lower-score gain share |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nine Men’s Morris | +0.297 | −0.074 | 72.30% | 69.52% | 71.36% |
| Shaded photovoltaics | +0.253 | −0.079 | 64.08% | 58.44% | 62.03% |
| Correlated retention | +0.330 | −0.020 | 66.53% | 65.28% | 65.65% |

Each logged dynamics trajectory matched 10.2–10.7 bank policies on average. The point-selected candidates had effective sample sizes of 13.5–14.5 and average optimism of 0.33–0.37 raw return. Subtracting one estimated standard error reduced the number of changes from 22 to nine across the 60 dynamics cases. The selected alternatives still lost gain on average in all three families. Fresh complete audits accepted the same number of repairs in all arms, and their released policies caused zero observed raw losses in fresh assessments. The release test establishes sufficient gain against retreat. These results show that a valid release can still lose gain against the stronger incumbent.

## Center the gain comparison before ranking

On a separate disclosed cohort, compare the same estimators after subtracting a predictable forecast of the incumbent's return. Form each forecast before its outcome from the earlier incumbent-compatible trajectories and the earlier protected screen. The candidate and incumbent both integrate a common fixed offset to the same value under correctly weighted trajectories. Subtracting it therefore preserves the gain contrast in expectation. Estimate each offset from past episodes so it is independent of the next reset and logging assignment. [Centered cells](wide_transfer/centered-event-bank-development.csv)

| Dynamics family | Incumbent | Shared point ranking | Centered point ranking | Centered lower score |
| --- | ---: | ---: | ---: | ---: |
| Nine Men’s Morris | 71.17% | 69.09% | 70.67% | 71.17% |
| Shaded photovoltaics | 68.43% | 66.58% | 68.43% | 68.43% |
| Correlated retention | 65.36% | 60.86% | 64.99% | 66.28% |

Centering cut the dynamics point-ranked changes from 22 to five across 59 eligible draws. Among changed candidates, the estimated standard error was 0.067–0.095 in the two families with centered point-ranked changes, compared with 0.240–0.307 for the uncentered changes in those families. The centered lower score changed one of 59 dynamics repairs and one of 57 misdirected repairs. It avoided most of the loss from optimization, while the released gains still fell below 80% in every dynamics family.

## Allocate logging probability to the least covered command paths

Use another group of disclosed identities to compare the original mixture with one fitted on the public discovery paths. For each path, group the bank by its replayed commands. Choose a probability mixture that maximizes the minimum probability of any discovered group, preserving at least 20% for the incumbent and a positive uniform reserve over every proposal. Rank both mixtures with the same centering rules and use fresh complete audits after choosing a policy. The weights of actual logged paths still come from exact compatibility with their observed commands. [Allocation](wide_transfer/event_logging_cover.py) · [Allocation results](wide_transfer/coverage-event-bank-development.csv)

In dynamics, the predicted minimum logging probability across the discovery groups rose from 1.19–1.49% to 8.84–9.25%. At the same 48-reset budget, both score rules using the new mixture kept the incumbent on all 59 eligible dynamics draws. In misdirected cases its point ranking changed one policy and its lower score kept every incumbent. The new allocation therefore recovered the incumbent's gain, with gains of 59.92–73.79% of the oracle bound in dynamics. Higher probability for the discovered action paths left too little evidence of positive gain from a replacement at this budget. [Matched coverage and gain](wide_transfer/coverage-event-bank-development.csv)

## Probe each event extension directly

A final disclosed comparison used 18 further identities per family and law. Hold the incumbent event decision fixed on common histories. Probe only an additional event rule and allocate protected trials to alternatives with fewer actual disagreements. Fit individual extensions and compose two only when they alter separate discovery histories. Audit the resulting policies on fresh resets. This method changed four of 53 eligible dynamics repairs and five of 51 misdirected repairs. All selected changes used one extension. The changes to mean dynamics gain were +0.14, −0.52, and +0.66 oracle percentage points. Both the targeted comparison and the shared bank recovered less gain than the high-sample replay. [Extension implementation](wide_transfer/event_overlay_development.py) · [Extension results](wide_transfer/event-overlay-development.csv)
