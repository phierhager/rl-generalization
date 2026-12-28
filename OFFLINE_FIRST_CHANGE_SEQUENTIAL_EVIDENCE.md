# Stop rechecking adverse modes once the policy is certified in them

With several adverse modes, a fixed balanced audit spends the same number of resets ruling out easy and difficult harm directions. This controlled comparison compares balanced rounds with a rule that stops testing a mode after its independent harm certificate passes. The adverse harm rates are unknown to both audit rules. They use the same fixed pre-action gate and partly observed raw outcome counts. [Single-look evidence cost](OFFLINE_FIRST_CHANGE_EVIDENCE_COST.md)

Use the same cumulative reset grid as the single-look comparison, extended to 12,288 and 16,384. Divide the original one-sided error allocation across all predeclared looks and modes as well as the three risk bounds. A pass in a tested mode remains available for the rest of the stable audit period. A renewal across another change needs evidence about that changed condition. The simultaneous confidence event validates data-dependent stopping, even if the number of tested modes differs between draws. Charge two interactions for a protected reading plus another 126 whenever the controller gets a complete return. After all modes pass, operate the fixed gate with favorable oracle-normalized gain of 0.82.

Run 4,096 paired replications in each fixture, sharing protected draws across allocation arms. Compare unequal, reversed, and equal mode difficulties and an unsafe alternative, with zero or 0.5% unknown changed mass. Score cumulative and final gain at five interaction deadlines, including every abstention. Require a five-point cumulative gain lift at 524,288 interactions in both unequal-difficulty fixtures at zero unknown mass, and measure whether either arm reaches 80% mean final gain with 0.5% unknown mass. In the unsafe alternative report every erroneous release. The settings describe reduced fixed-policy audit fixtures. [Implementation](wide_transfer/first_change_sequential_evidence.py)

| Fixture | Unknown mass | Interaction deadline | Cumulative gain, equal rounds | Cumulative gain, stop resolved modes | Final gain, stop resolved modes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unequal difficulty | 0% | 524,288 | 29.64% | 46.82% | 82.00% |
| Reversed difficulty | 0% | 524,288 | 30.04% | 46.99% | 81.98% |
| Equal difficulty | 0% | 524,288 | 43.43% | 49.11% | 82.00% |
| Unequal difficulty | 0.5% | 1,048,576 | 16.71% | 40.57% | 81.90% |
| Reversed difficulty | 0.5% | 1,048,576 | 16.91% | 40.71% | 81.76% |

Both primary cumulative lifts cleared five points. With 0.5% unknown mass in the first unequal fixture, the median confirmation cost among releases dropped from 849,374 interactions under equal rounds to 487,294 at the largest deadline. Both unequal fixtures cleared 80% final gain one registered deadline earlier. Cumulative gain remained below 80% even at the largest deadline in every fixture. Both methods made zero releases in the unsafe alternative across all tested budgets. All 80 matched summaries reproduced with SHA-256 `7f4b33513e4be1a603c532e7e3113f4671b04dd75b1a918df3e1c2c7830c9113`. [Per-deadline outcomes](wide_transfer/first-change-sequential-evidence.csv)
