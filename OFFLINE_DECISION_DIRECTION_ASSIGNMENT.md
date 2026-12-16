# Measure information in the return contrast needed for a decision

Repeated assignments increased aggregate variation under a fixed fitting budget, and the gain improvement depended on the decision problem. A trajectory's total assignment variation can be large while a particular action contrast remains unidentified. We test the distinction in bounded terminal feedback with exogenous public contexts. [Randomized assignment development](WIDE_TRANSFER_REPEATED_HISTORY_ASSIGNMENT_DEVELOPMENT.md)

Each episode visits two public contexts. A signed binary assignment contributes its sign to the feature for the visited context. Use the episode averages \(X\) and terminal payoff \(Y=0.5+X\theta+\epsilon\). The two true effects are independent symmetric values of magnitude 0.20, and independent noise has magnitude 0.11. Compare independently assigned decisions, assignments shared within a context, and one shared assignment for the whole episode. Vary horizon, context imbalance, per-episode occupancy variation and the number of fitting resets. Compare policy pairs that disagree in one context, disagree in both in the same direction, or disagree in opposite directions. Evaluate the contrasts at equal context frequencies, so context imbalance in the training log can matter to the target pair.

Let \(G=X^\top X\) and \(M=(G+\lambda I)^{-1}\). For a contrast vector \(d\) and effect magnitude \(B\), the exact conditional squared prediction error averaged over effects and terminal noise is \(\lambda^2 B^2 d^\top M^2d+\sigma^2d^\top MGMd\). The first term is regularization bias averaged over possible effects. The second is noise amplification along the requested contrast. A generic variation baseline predicts the log squared error from the log average trace of \(G\), with the squared norm of \(d\) as an offset. Fit that baseline on horizons 16 and 64, and test both forecasts on horizon 128. Require the directional forecast to have average absolute log error at most 0.20 and at most half that of the trace baseline. Use 2,048 paired repetitions per cell. [Reproduction](wide_transfer/decision_direction_assignment_study.py)

At fixed equal occupancy, the episode-level assignment produces feature rows proportional to \((1,1)\). The two effect vectors \((b,-b)\) and \((-b,b)\) then produce identical logged payoffs, and reverse the sign of the opposing-context policy contrast. Repeating this logging rule at any sample size leaves the relevant contrast unidentified. Assigning independently across the two contexts supplies an intervention that can distinguish the worlds. This example fixes the additive structure and action-independent context paths so that the identification question can be evaluated exactly.

## Results

The directional prediction met both accuracy criteria over all 144 horizon-128 cells. Its mean absolute log error was 0.0216, compared with 1.1525 for the trace forecast calibrated at the shorter horizons. The forecasts use the known linear structure and noise scale of this experiment. [All 432 cells](wide_transfer/decision-direction-assignment.csv)

At equal fixed occupancy with 72 resets, both the context-level and episode-level assignments had Gram trace 36. Their errors differed sharply when a policy reversed the direction of its choice across contexts.

| Assignment | Empirical MSE for same direction | Empirical MSE for opposite directions | Predicted MSE for opposite directions |
| --- | ---: | ---: | ---: |
| Per decision | 0.0810 | 0.0816 | 0.0805 |
| Per context | 0.00134 | 0.00136 | 0.00136 |
| Per episode | 0.00066 | 0.07984 | 0.08000 |

The episode-level design was the most precise for the pooled contrast and made the opposing contrast unidentified in all 2,048 samples. The two logging schemes gave the calibrated trace baseline the same input for each of those contrasts. The next empirical question is whether directional evidence predicts error when exploratory actions also change future contexts or reward interactions. A second run reproduced all records byte for byte with CSV SHA-256 `5a71409ea999426b413a35a3b33745bd597d0bc50a51e0694d20a7566be1a9c5`.
