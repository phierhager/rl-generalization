# Final validation and handoff

## Current hard-budget strengthening

- New hard-budget geometric and capped multiway-overlap profile converses,
  including exact optimal transcript values and a finite-grid LP for
  arbitrary finite banks. The geometric profile is history-free.
- Proved the exact hard-budget onset for positive gain in the symmetric
  specialists and the strict contrast with vanishing expected charge.
- Proved an exact finite-budget gain/risk frontier using scalar selective
  profiles, with a matching mixture of at most two solutions. Implemented the
  permutation quotient; at eight probes the total reachable-state count is
  1,164 for 8, 10, 100, and 1,000 worlds, not 6.46e21 labelled states.
  Added the specialist Chernoff-rate corollary with explicit attribution to
  the known classical channel-exclusion exponent.
- Recomputed all 112 FrozenLake budget/risk cells (28 budgets, 4 risks),
  all 20 archived gain/risk thresholds, and all four branching-bank
  thresholds. The weighted profile bound matches 9/20 FrozenLake optima,
  comes within 3 steps in every cell, and closes 167/190 steps of the summed
  KL-to-optimum gap. At rho=.05 and 80% or 90% gain, exact optimum and new
  bound both require 18 steps. Branching gaps fall to 1–2 unit probes.
- Reproduced the exact adaptive thresholds on the original fixtures;
  independently cross-checked the symmetric quotient against the general
  solver and small direct enumerations. Stored the full CSV grids with
  lower/upper optimum values, as well as a readable new figure.
- Retained prior 96,000 risk-margin rollouts, full-domain conic checks and
  failures of heuristic learners. At 27 steps the adaptive design has
  simultaneous lower gain .917369 and upper conditional harm .048455;
  the randomized fixed design has .815398 and .050424, respectively.
  The margin experiments and old repo-wide offline workflows were not
  rerun in this follow-up.
- Revised the related work to explicitly acknowledge known multiple-answer
  testing, DRD, hypothesis exclusion, rejection, and Bayesian regret
  exponents. The novelty claim is deliberately about the graded finite
  hard-budget formulation, sharp onset, exact symmetric frontier and
  reusable profiles; not standard data processing or known error exponents.

- All seven targeted regression tests passed in the working source. The
  anonymized manuscript uses the ICML style and compiles without unresolved
  references or citations or overfull boxes. The main body ends on page 6.
  The supplementary source archive contains experimental scripts and full
  generated tables and figures, with no identifiable repository link or
  internal review logs.

## Scientific limitations (not hidden)

The general finite profile grid remains a relaxation. Exact transcript profile
computation can be expensive in budget and number of worlds; the quotient
and exact frontier exploit the symmetry of the specialist family. The
FrozenLake comparison uses a custom finite known bank, not a general offline-RL
benchmark. Calibration is costly and the stronger profile bounds assume known
laws. The new evaluation is retrospective, not independent validation on a
new task. None of the rollouts establish safety in unseen worlds. The
literature search is not systematic; human review of the novelty and
proofs is still required.

## Author actions before submitting

- Personally check and approve the theorem proofs, results, references, novelty
  claims, and AI disclosure; arrange human expert review if possible.
- Verify current ICML author instructions, review obligations and deadlines
  through OpenReview; confirm author list, conflicts and profile.
- Submit the final anonymous PDF and supplementary ZIP using the conference
  portal, with no identifiable repository link. No submission has been made.
