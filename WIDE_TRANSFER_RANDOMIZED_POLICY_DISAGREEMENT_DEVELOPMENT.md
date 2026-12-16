# Randomize where one policy replaces another

A fixed controller repaired some disclosed objective changes with a small protected fitting budget, but repeating the search during live service consumed cumulative gain. This comparison asks whether randomized disagreements recover more from an equally sized candidate-selection budget. Keep the archived controller and fit a cold and an anchored challenger on the same 16 current-law episodes in each arm. Where the ordinary observations support the same numeric layout, record the eight most commonly visited archived groups where the cold policy disagrees with the incumbent. Use only their public group identities. [Live timing comparison](WIDE_TRANSFER_PROTECTED_NUMERIC_CHALLENGER_DEVELOPMENT.md)

For each of eight independent assignments, select a random subset of those groups and test two complete controllers. One uses the challenger in the selected groups, and the other uses it in the complement. Randomize execution order. Estimate each group's marginal effect by multiplying the pair's half-difference in terminal return by that group's assignment sign. The sign comparison estimates an average effect over random assignments of the other groups. Whole trajectories allow a changed decision to alter any subsequent state. The eventual hybrid uses the challenger in the groups with positive estimates. An independent eight-reset screen compares the incumbent, the two fitted challengers and the hybrid. A matched full-policy control spends all 24 resets comparing the first three complete policies. Evaluate the chosen policies on independent matched resets. [Implementation](wide_transfer/randomized_policy_disagreement_development.py)

| Disclosed family and law | Full-policy comparison | Randomized disagreements | Hybrids chosen |
| --- | ---: | ---: | ---: |
| Freeze–thaw stationary | 76.25% | 77.62% | 3 |
| Freeze–thaw dynamics | 71.40% | 71.75% | 3 |
| Freeze–thaw objective | 52.69% | 54.93% | 7 |
| Freeze–thaw observations | 45.71% | 45.71% | 0 |
| Delta-sigma stationary | 81.72% | 80.68% | 2 |
| Delta-sigma dynamics | 73.81% | 74.76% | 1 |
| Delta-sigma objective | 81.82% | 82.81% | 4 |
| Delta-sigma observations | 58.12% | 58.12% | 0 |

The composition lifted mean protected gain by at most 2.24 points and missed a five-point improvement in every condition. Different readout layouts led both methods to the same whole-policy screen in both observation edits. The logged comparisons and independent assessments found zero raw losses under protected ordinary resets. All 256 arm records reproduced byte for byte. Draws 2306220–2306235 were fresh within these disclosed families. [Reproduced outcomes](wide_transfer/randomized-policy-disagreement-development.csv)
