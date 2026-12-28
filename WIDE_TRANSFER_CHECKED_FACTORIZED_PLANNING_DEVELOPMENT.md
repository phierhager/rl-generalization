# Learn transition structure before planning through it

Supplying the true compact-state transitions restored full-horizon gain in disclosed latch exchange. Try to learn the useful part of that transition structure with protected observations and an explicit check for dependence on commands. Keep the clock-dependent return fit and the reconstructed readout shared across the planning comparisons. [Transition substitution](WIDE_TRANSFER_CLOCK_PLANNING_DEVELOPMENT.md) · [Learner](wide_transfer/checked_factorized_transition_development.py)

The learner finds mutually reachable groups in the modal action graph. It aligns groups only when their action-labelled transition maps have a unique common ordering. The pooled model estimates group changes given the current group and estimates register deviations given the modal successor. Factorization needs a positive independent improvement in log score. On the same independent records, command assignments at group changes supply evidence against exogeneity. The group-change command probabilities used in the test are fitted before that holdout. Under exogeneity and uniform conditional assignment, the resulting likelihood factors form a nonnegative test process. A running factor of 40 rejects that assumption. The learner uses the four-step empirical planner when it declines the factorization. All candidates are evaluated on additional protected returns. The prediction and command checks screen a proposal for testing. They provide no guarantee of positive gain.

Twenty complete protected episodes fit the returns and transitions. Eight additional episodes select lag candidates, eight check the delay models, and eight independently check the structural pool. Use fresh draws 2268600–2268615. One disclosed stress variant renews the target independently with probability .02. The other renews with probability .06 after one particular command, giving the same marginal renewal rate under uniform exploratory actions.

| Disclosed comparison | Four-step empirical | Full empirical | Checked factorization | Factorization accepted |
| --- | ---: | ---: | ---: | ---: |
| Parametric modes, five laws | 70.01% | 70.18% | 70.13% | 80/80 |
| Latch exchange, five laws | 82.12% | 81.80% | 82.92% | 72/80 |
| Latch dynamics edit | 89.14% | 84.71% | 90.29% | 14/16 |
| Latch observation edit | 82.05% | 83.60% | 82.68% | 14/16 |
| Faster independent latch renewal, five laws | 81.73% | 79.09% | 82.77% | 77/80 |
| Command-driven latch renewal, five laws | 83.32% | 84.66% | 83.32% | 0/80 |

The command-dependence check detected all 80 command-driven runs and rejected none of the 80 faster independent runs. The factorization improved mean full-horizon gain by 5.58 points in latch dynamics. The same pool did not beat full empirical planning in the recoded latch or improve parametric gain. Those limitations matter when moving to new families. Independent executions matched all 960 fixed-law records. The CSV SHA-256 is `4492bdce1bde6f8783667e54b19018ae9405fcba5131d553499073f96abbf3e6`. All recorded assessments preserved scope. [Matched records](wide_transfer/checked-factorized-transition-development.csv)

## Identify the alignment only when the decision depends on it

Consider two contexts that each have two states and the same within-context command graph. One command holds the state and one swaps it. Both state correspondences across contexts preserve that graph. A protected commitment sets the starting state in the first context. The process switches to the second context with probability .03 on each remaining step, and its terminal return is one there when the arriving state has label one and zero otherwise. If it never switches, the return is one half. A reference commitment chooses the starting label uniformly. The candidate commits to label one. Both policies then hold until termination.

When the switch preserves the label, the gain over the reference is $[1-(.97)^{H-1}]/2$. When it flips the label, the gain has the same magnitude and opposite sign. There is no difference in either within-context command graph, in the switch probability, or in trajectories ending before the first switch. The return check must observe the crossing, use another justified alignment constraint, or preserve both models in the decision calculation. If the continuation assigns equal value to the two incoming states, the unresolved alignment has zero effect on this comparison. This example identifies the part of the graph ambiguity that a gain certificate must resolve.

## Test admission, withdrawal and independent recertification

Use disclosed live draws 2268800–2268815 under the same arbitrary edit clocks, independent gain and pressure audits, budgeting and service monitors. The 40 protected delay probes supply four disjoint folds of 20, eight, six and six for fitting, selection, delay verification and the factorization test. All arms allow 20 complete returns per fit and use the same admission procedure. The matched stationary return arm uses the existing contextual return fit. The other arms fit clock-dependent returns. The checked factorization arm plans four steps whenever the independent structural check fails. [Live implementation](wide_transfer/checked_factorized_live_development.py)

| Disclosed edit | Matched stationary return, final | Four-step clock planner, final | Checked factorization, final |
| --- | ---: | ---: | ---: |
| Parametric dynamics | 59.67% | 66.97% | 67.06% |
| Parametric observation | 59.91% | 62.57% | 62.47% |
| Latch dynamics | 72.81% | 67.19% | 68.23% |
| Latch observation | 63.76% | 78.21% | 78.24% |

In the latch recode, the checked arm nominated a pooled controller in 13 of 16 histories. Its final gain exceeded the four-step clock planner by 0.03 points. Early gain was 5.89% in both clock arms and 4.81% in the matched stationary fit. On the latch dynamics edit the matched stationary fit retained more gain than either clock planner. The fixed-law pool improvement did not establish better live recovery at the matched budget.

Independent execution reproduced all 672 records with SHA-256 `90c2c28c164bc80f9a7e9820fbcc8f9ccae1fe8d133766acf3697b087406b6a9`. All three arms incurred a raw loss in the same misdirected parametric draw. There were zero paid or scope failures and zero final active controllers in the adverse laws. These small disclosed cohorts do not establish the 5% harm target. [Live records](wide_transfer/checked-factorized-live-development.csv)

A fresh cohort on draws 2269000–2269011 added the one-step clock controller. In parametric dynamics, final gain was 51.32% with the matched stationary fit, 56.55% with one-step clock planning, and 61.05% with four-step clock planning. In the latch recode, these gains were 66.41%, 81.60%, and 84.33%. Checked factorization reached 84.62%. The latch recode had zero early gain under all four arms. Independent execution reproduced all 672 records with SHA-256 `7520ee8ea69a79f02a8e11830fe9a5b2c4291f6f19382bef0e2f1945171a5375`. There were zero raw, paid or scope losses and no final adverse active controllers. The gain comparisons support clock-conditioned proposals and short lookahead in disclosed environments. Early recovery remains unresolved. [Matched depth comparison](wide_transfer/checked-factorized-clock-depth-live-development.csv)
