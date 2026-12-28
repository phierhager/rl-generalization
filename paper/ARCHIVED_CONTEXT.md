# Anonymized excerpts of the archived controlled offline studies

These statements summarize the existing project reports. They are not new
experiments run for this paper and are not inputs to the joint KL bound.

- Controlled aliasing: two loggers have identical marginal action frequencies
  at every decision time. One observes repeated use of the candidate's
  higher-credit command, while the other only observes the lower-credit command.
  The latter produces identical logs for candidate gain +0.30 and -0.05.
  With direct complete trajectories, the joint audit has 90% power in the
  invariant world at 825 logged episodes with 10% candidate share and 8,301
  with 1% candidate share. This is a separate calculation.
- Earlier registered confirmatory study: branching joint-model unsupported
  mass 8.71%, gain +0.410, zero observed harms. The continuous-control best
  point estimate had simultaneous upper harm bound 9.47%. Both prespecified
  scientific criteria were missed.
- Follow-up structural planner after the failed study: new held-out protocol
  used 1,024 draws per family. It fit structural models from the logs and
  maximized displacement among candidates whose lower gain bound was positive.
  The prespecified frontier extension was 0.10. Comparison rows:

  | Family | Baseline mass | New mass | Gain | Harm | Simultaneous upper harm |
  |---|---:|---:|---:|---:|---:|
  | Branching | .0991 | .2566 | +.0893 | 0/1024 | .0089 |
  | Damped control | .1164 | 1.0000 | +.0696 | 0/1024 | .0089 |

  Outside-class stress with frozen policy and logs: all 16 deployments per
  family caused harm at the largest budget.
- Held-out Minari: native blend Brier score .1503, disagreement .1415. These
  numbers are context, not evidence for the joint-information method.

The full archival workflow reports were not rerun in the final paper validation.
The main conclusion and all new numerical comparisons are independently
reproducible using the included paper code and fixture files.
