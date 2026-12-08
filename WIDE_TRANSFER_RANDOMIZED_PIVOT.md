# Randomized late decisions

This development experiment uses the disclosed Hanabi, chaotic synchronization, and delayed diagnosis tasks. Deferring commands with measured early terminal effects increased late discoveries in delayed diagnosis. The existing composition bank gained little from the extra outcomes. Here we randomize one late decision so its effect on return can be estimated under a shared continuation. The study covers every stationary law and each changed law in isolation. An independent future panel would be required to establish transfer through arbitrary-time changes.

## Data collection

For each family, law, and draw, use the existing two-suffix termination diagnostic. Draw a protected command sequence independently for each exploration reset from the catalogue left by the diagnostic. Spend up to 2,048 interactions on a timing scout. Choose the latest of one-eighth, one-quarter, one-half, and two-thirds of the usable horizon where at least half the scout resets reach the decision and the conservative remaining assignment capacity predicts at least 12 reaches per command. Use the first action when no tested time qualifies. This rule uses reach and budget only. At the chosen time, substitute a randomized command from the deferred catalogue, or the full protected catalogue when the diagnostic finds none. Randomize order within complete blocks that assign each command once. The assignment is independent of the public history and continuation given that the reset reaches the decision. Include resets that end early in the interaction and reach counts. Fit the response only on resets that reach the decision. Count diagnostic, timing, and randomized exploration interactions together against a shared cap of 16,384.

Half of the assignment blocks make up each validation fold. The readout uses only the public observations before the assignment. The history features combine the existing current and discounted measurements with the fraction of their projected values above four preset thresholds. Standardization and projection are fitted on the training fold. Each action needs six observed assignments in each fold before contextual fits can be used.

## Competing structures

- The constant model estimates one smoothed mean normalized gain per command.
- The independent model uses a logistic response for each command with ridge weight 0.05 on nonintercept coefficients. The exclusive model uses the same weight.
- The exclusive model shares a softmax across commands, multiplied by a learned success scale in `[0,1]`. This tests whether the commands compete for the same opportunity. Their modeled gains sum to the shared scale in every history.
- The validated rule uses the independent fit only when it lowers log loss relative to the constant model by at least 0.005 in each held fold. It uses the exclusive fit only when it clears the same margin against both models in each fold. Otherwise it retains the strongest model already admitted. The final fit uses both folds.
- The shared composition bank learns from the same diagnostics and randomized trajectories and gets its existing additional screen of up to 2,048 interactions.

Each late-choice policy follows the same exploration distribution before and after the decision. It takes the highest-scoring command at the decision. It retreats there if the fit discovered no gains. All proposals face the existing independent protected gain audit and 32 further assessment resets. The audit and assessment each start a separate policy random stream. Each proposed policy receives a score on assessment resets even when the audit withholds release, in which case the reported released return is the retreat payoff. Record marked terminal failures as a separate diagnostic. The study uses the existing protected envelope and makes no claim about unprotected harm.

## Registered evaluation

Use draws `1090300` through `1090307` for each of the five laws. Report reach, gains, held log loss in each fold, selected structures, release, and failure diagnostics for every arm. For the primary development gate, the validated arm must improve mean released return by at least 0.025 over both the same-design constant rule and the shared bank in at least two of the three families. Average the five laws within each draw and use a one-sided exact paired sign test for each comparison at `0.05 / 6`. Raw candidate return and log loss attribute a failure to representation, structural validation, or independent certification. Keep all draws and arms in the report.
