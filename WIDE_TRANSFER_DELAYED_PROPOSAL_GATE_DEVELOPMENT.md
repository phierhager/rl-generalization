# Distinguish access to fitting from the adequacy of the delay model

The held-out catalyst run produced no delay fits. Instrumented repetitions on four fresh disclosed draws per law found 37 visits to the delay proposal slot. All 37 had compact observations and enough fitting budget. The passive gate declined all of them, and the portfolio proceeded to terminal-transition proposals. The analogous wake and optics runs finished their proposal routing without visiting the delay slot. [Held-out result](WIDE_TRANSFER_STRUCTURAL_REPLY_RECOVERY_EXTERNAL_RESULTS.md) · [Instrumented visits](wide_transfer/delay-gate-access-development.csv)

## What interventions identified

In a separate fixed-law experiment, 64 full randomized fitting episodes and 16 independent calibration episodes identified the two-step command delay on every ordinary catalyst draw with that delay, and the three-step delay on all 12 observation-edit draws. The independent controller reached 87.08%–93.50% across five laws, compared with 61.00%–77.66% when using the current observation directly.

With 16 short model episodes and 20 full terminal-return trials, both short methods identified a positive delay in all 60 draws. Directed fitting reduced uncertainty in within-state action comparisons and reached 67.81%–72.89% gain, compared with 56.73%–64.76% using the same fitting budget. A separate 32-episode randomized fit reached 56.69%–67.85%. Short protected observations identified predictive delay with fewer interactions. They still left less evidence for selecting actions with high long-horizon returns. [Full fitting records](wide_transfer/catalyst-delay-full-fit-development.csv) · [Matched fitting records](wide_transfer/catalyst-delay-direction-fit-development.csv)

Independent execution reproduced all 84 access records and 300 fixed-law records. The access draws were 2265100–2265103 and the fixed-law draws were 2265000–2265011. The access, full-fit and directed-fit SHA-256 digests were `2567c06a7563aaf3cad17723bafa45b7bf3992542220ee85b3ce98fa80904e7b`, `68aa6a4d25dafbca3ae1916be832b156d5eedabedab64f9b2073e7ac90117cd6` and `1e18f94ed23c18236fefc82852cd09498ce8b085f9e308f449f4a7e1d957a8a9`. [Runnable diagnostic](wide_transfer/delayed_proposal_gate_diagnostics.py)

## When the slot is opened during live service

On 12 fresh disclosed draws per law, replacing the passive trigger with short protected probing and the original full return fit raised mean final catalyst gain from 27.86% to 62.85%. The staged directional alternative reached 51.73%. Both alternatives used the original independent gain and pressure admission, repair and scope checks.

| Catalyst law | Passive gate final gain | Protected probing with full fitting | Staged directed fitting |
| --- | ---: | ---: | ---: |
| Stationary | 32.69% | 72.63% | 59.46% |
| Dynamics | 33.73% | 77.35% | 58.32% |
| Objective | 29.71% | 49.55% | 28.51% |
| Observation | 11.36% | 70.79% | 63.39% |
| Action semantics | 31.81% | 43.94% | 48.97% |

The protected probe arm preserved the other disclosed native, wake, optics, concurrent fault and lagged-feedback gains. On refractory telegraph control, it spent protected interactions without identifying a delay. Its final gain fell from 31.02% to 15.98% across ordinary laws. The staged directional arm finished one misdirected telegraph draw with an active controller. Across all arms no raw, paid or scope losses were observed and all inadequate-protection draws refused before interaction. This is disclosed development on draws 2265200–2265211. [Live comparison](wide_transfer/protected_delay_admission_development.py) · [Live records](wide_transfer/protected-delay-admission-development.csv)

Independent execution reproduced all 1,836 live records byte for byte. The SHA-256 digest was `9c3baf8ed9f39a009fc1636bb3bd517cbebdfd6ec6ed970fe218e0e09378b84c`.
