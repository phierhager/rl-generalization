# Diagnose remaining gain shortfalls after identifying delay

The held-out excitation study transferred in parametric mode control and latch exchange. Neither reached the joint near-oracle target. The following development comparisons used those disclosed worlds and fresh draw namespaces. [Verified held-out results](WIDE_TRANSFER_PROTECTED_EXCITATION_EXTERNAL_RESULTS.md)

## Check the return ceiling of the available state representation

For each law and reset profile in parametric control, enumerate all 81 deterministic tables that map the current relay position to an action. Supply the exact current relay, and score each table through the full simulator. Also enumerate open-loop periods of two to five commands. The public-information witness reconstructs continuous motion from the reset profile and executed commands using the task model.

| Law | Best stationary relay table | Best short periodic program | State-informed witness |
| --- | ---: | ---: | ---: |
| Stationary | 77.06% | 78.88% | 100.00% |
| Dynamics | 78.82% | 80.52% | 100.00% |
| Objective | 76.97% | 79.11% | 100.00% |
| Observation | 77.06% | 78.88% | 100.00% |
| Actions | 77.06% | 78.88% | 100.00% |

Even exact knowledge of the relay leaves the stationary policy class below the 80% target in every law. The enumeration concerns these two restricted classes. It supplies a reason to test policy dependence on history and timing. All 20 profile-law results matched a separate run. [Class enumeration](wide_transfer/parametric_controller_class_diagnostics.py) · [Exact records](wide_transfer/parametric-controller-class-development.csv)

## Apply contextual fitting without family-specific tuning

On independently repeated live draws 2267200–2267211, the latch observation edit reached 42.33% final gain with full protected excitation, 51.96% with the matched global-depth fit, 65.28% with the checked contextual fit, and 70.18% with directed returns under that contextual fit. Both contextual methods nominated a distinct context model on 11 of 12 draws. The early gain on this edit was zero in all four arms. On the parametric dynamics edit the short matched arms all reached 60.22% final gain and made no contextual nominations. The comparison reproduced all 672 records, with zero raw, paid and scope failures and zero adverse final active controllers. [Matched live comparison](wide_transfer/disclosed_excitation_transfer_diagnostics.py) · [Live records](wide_transfer/disclosed-excitation-context-development.csv)

## Test timing features with matched terminal-return evidence

All variants use the same 64 protected randomized fitting episodes, 16 predictive checks and independent return assessment. Fitting a fixed bank of clock harmonics improved mean fixed-law gain from 65.26% to 71.98% in parametric control and from 80.08% to 89.62% in latch exchange. The harmonic fit reached 72.44% after the parametric dynamics edit, compared with 60.56% for the stationary return model. The recoded latch reached 75.60% versus 67.88%. These are fixed-law proposal comparisons. They measure the effect of a richer representation under the same interaction budget. [Timing comparison](wide_transfer/clock_dependent_return_development.py) · [Matched records](wide_transfer/clock-dependent-return-development.csv)

The independent runs matched the relay enumeration, live comparison and fixed-law clock comparison. Their SHA-256 digests were `7e9d50dad9172c359ee2fb18e603e8f44969d2039496582d40ac044a159bbd95`, `879c08769962470b261ccd858a775bf164e848a14ac28fa043d70e25b1025d10`, and `6d1f07cba9db1f891b9acce3a1f8dafe078479ac2971ea025e07fa0aeb4e1ebb`.

With 20 fitting episodes and eight predictive checks, clock harmonics reached 69.77% in parametric control and quarter-of-episode features reached 79.54% in latch exchange. The matched stationary return fits reached 66.85% and 76.07%. With 32 fitting episodes and eight checks, those timing fits reached 70.03% and 81.10% against 66.55% and 77.09%. Both budget settings use the same draw roster to match reset conditions. Independent executions reproduced all 720 records. [Short-budget timing records](wide_transfer/clock-dependent-return-budget-development.csv) · [Downstream planning experiment](WIDE_TRANSFER_CLOCK_PLANNING_DEVELOPMENT.md)
