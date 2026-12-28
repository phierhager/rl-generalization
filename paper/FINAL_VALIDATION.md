# Final validation and handoff

## Completed

- Extended the specialist relaxation to all gain and harm targets (including
  the high-gain regime and the opposite direction of Bernoulli KL asymmetry).
  Added a proof, endpoint cases, and 12 independent unsymmetrized conic checks.
- Clarified finite-KL, stopped-history, zero-charge/infimum, and exposure
  assumptions. Added an explicit conservative sufficient hard budget for
  strict-feasibility class identification; it is not a matching upper bound.
- Corrected the specialist tradeoff figure to conditional harm and distinguished
  model guarantees from statistical validation.
- Added the exact randomized fixed-schedule competitor. Verified the ordering
  deterministic fixed <= randomized fixed <= adaptive at all 14 budgets from
  0 through 39. Export and execute the optimal designs, including a risk margin.
- Ran 96,000 new simulator deployments at fixed seeds. At 27 steps the adaptive
  design has simultaneous lower gain .917369, unconditional harm upper .045504,
  conditional harm upper .048455; the randomized fixed design has .815398,
  .042396, .050424 respectively. Neither 18-step design certifies the conditional
  cap. All rows and counts are retained.
- Recomputed the original independent three-world lower-bound fixture:
  50.3176386 and 56.6073462 at 80% and 90% gain. Full-domain checks agree with
  the closed form to maximum absolute error 2.8e-7 unit probes.
- Three targeted regression tests passed both in the working source and in a
  separately extracted anonymous supplement. The full repository-wide test
  suite and old long-running offline workflows were not rerun in this pass.
- Shortened and focused the narrative, added the close-prior-work distinction,
  clarified gaps, added a verified Gymnasium citation, and revised figures and
  related-work table. The literature comparison is not a systematic novelty
  review. The archived results are contextual and remain separately documented.
- Compiled the anonymized manuscript with the official ICML style using
  Tectonic (XeTeX with embedded metric-compatible Liberation fonts). Final PDF:
  12 pages including references and appendix; main text ends on page 6.
  No undefined references, unresolved citations, overfull boxes, or suppressed
  running title in the final TeX log. Inspected rendered pages.
- Anonymous supplementary archive contains only paper source, immediately
  relevant solver code, fixture CSVs, figures, archived context summaries,
  dependencies, and reproduction instructions. It excludes repository identity,
  author metadata, .git, and internal review history. Upload the ZIP separately
  from the PDF; do not link the identifiable project repository in the submission.

## Scientific limitations (not hidden)

The core change-of-measure technique is established; novelty rests on the graded
joint release-law formulation and sharp separation family. The relaxation is
not tight; hard-budget optima are larger. The FrozenLake comparison uses a
custom finite known bank, not a general offline RL benchmark. Calibration is
costly and estimated information bounds weaker. The new risk-margin rollouts do
not establish safety in unseen worlds.

## Author actions before submitting

- Personally check and approve the theorem proofs, results, references, novelty
  claims, and AI disclosure; arrange human expert review if possible.
- Verify current ICML author instructions, review obligations and deadlines
  through OpenReview; confirm author list, conflicts and profile.
- Submit the final anonymous PDF and supplementary ZIP using the conference
  portal, with no identifiable repository link. No submission has been made.
