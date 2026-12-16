# Separate the evidence for action delay and terminal gain

This disclosed study varies the interventions on an existing lagged-feedback process. In the quiet variant, the target is constant within each reset. The passive reference therefore reveals little about occupancy changes. The intervention applies independently randomized commands for at most 32 steps and then retreats. Eight scoped episodes train a delay predictor and four independently check it. A positive delay margin permits a complete return fit. The usual held-back gain and pressure audit governs deployment. [Runnable comparison](wide_transfer/delayed_feedback_excitation_development.py)

| Quiet lagged-feedback law | Passive gate final gain | Protected probe early gain | Protected probe final gain |
| --- | ---: | ---: | ---: |
| Stationary | 1.29% | 93.52% | 93.52% |
| Dynamics | 5.40% | 93.00% | 93.00% |
| Objective | 5.22% | 0.00% | 84.54% |
| Observation | 6.10% | 0.00% | 84.76% |
| Action semantics | 2.67% | 5.05% | 78.34% |

The short probes cost a mean 442 interactions per quiet condition, before the separate complete return fit. The ordinary lagged-feedback process and concurrent fault isolation had identical outcomes with and without the new gate. The refractory telegraph process spent 408 interactions per draw on probes, nominated no delayed controllers, and fell from 15.05% to 11.55% final gain averaged across its five ordinary and two adverse laws. Across all 672 arm records, the observed raw, paid, and scope loss counts were zero. All adverse final active counts were zero. These are 12-draw disclosed comparisons.

## Direct protected comparisons of reachable goals

The cheaper return proposal learns command transitions from 16 short protected episodes. It constructs shortest-path policies within observed mutually reachable components, compares their terminal returns with two protected repetitions per variant, and uses a separate four-episode screen for the combined choice. A fresh set of fixed-law resets scores the proposal quality. The randomized reference fits terminal returns on 32 full episodes and uses eight more to choose a delay. [Runnable comparison](wide_transfer/delayed_feedback_goal_trials_development.py)

The direct proposal used 44.37% fewer fitting and screening interactions in ordinary lagged feedback. It proposed a controller in all 60 draws and reached 88.61% mean screened proposal gain across the five laws. The randomized fit reached 98.41%. Short predictive checks declined to propose a delay-aware controller for either concurrent fault isolation or refractory telegraph control. The randomized fits reached 51.51% and 47.06% in those families. A usable delayed transition model permits a cheaper targeted return test, with lower attained gain here. Live admission and recertification require a separate evaluation.

Independent runs reproduced all 672 live records from draws 2261900–2261911 and all 360 fixed-law records from draws 2262600–2262611. The SHA-256 digests are `fbc2655ac5af3be0e6f3a1e9c314262accb5affd8e5ac3ea7a4fd6477face21f` and `9be4bd7b651f879d73ed05b5e994bf672c7566315e32c55c1bc41c1cd7321e2a`. [Live records](wide_transfer/short-delay-probe-development.csv) · [Fixed-law records](wide_transfer/protected-goal-comparison-development.csv)

## Live admission exposed the cost of committing to a weaker proposal

Both arms use completed-readout monitoring, checked graph repairs and the independent operating audit. The new arm tries graph goal comparisons before the existing randomized terminal-return fit. On the quiet process, it reduced the mean early gain across the five ordinary laws from 41.49% to 29.10% and final gain from 78.01% to 52.27%. Its stationary controller reached 51.42% versus 93.49%. The action edit improved early gain from 6.42% to 23.96% and lost 3.68 points at the final clock. The ordinary lagged process also lost 12.71 early points and 4.76 final points on average. Both arms had zero observed raw, paid or scope losses and zero final active controllers on the adverse laws. [Live comparison](wide_transfer/delayed_feedback_fast_live_development.py)

## Reset context improved the selected returns at a cost in coverage

The conditional arm assigns goal variants in advance for each reachable group and compares returns within the group observed at the start of the episode. It requires two authenticated returns per variant, at most 24 trials, and observed persistence of that group throughout each trial. In the quiet process it nominated 23 of 60 controllers with mean 92.41% gain on independent checks among nominations. The pooled arm nominated 56 of 60 at 62.65% mean gain among nominations. Counting abstention at zero, the conditional arm reached 35.42% and the pooled arm 58.48%. All 60 ordinary lagged-feedback draws showed a group change during the first full conditional comparison, leading the conditional shortcut to abstain. The paired results isolate incomplete per-context evidence and loss of context persistence as limitations of the shortcut. [Conditional comparison](wide_transfer/delayed_feedback_context_trials_development.py)

Independent execution matched all 672 live records on draws 2262700–2262711 and all 480 conditional comparison records on draws 2262800–2262811. The SHA-256 digests are `0a5ea0a703a3ad5732c059f85303cd535ec76ba5ab2bfcafcc5af7bd89fcfc8a` and `ac6a1e246497b1897565d67b93651671540656ab91cb77274f9d751cfb2ce3d6`. [Live goal records](wide_transfer/short-delay-live-goal-development.csv) · [Conditional return records](wide_transfer/short-delay-context-return-development.csv)
