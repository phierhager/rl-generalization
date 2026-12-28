# Use a short motion check before spending the full repair allowance

The mixed motion survey improved late recovery in rotating flow and reduced early gain in articulated trailer. This development comparison tests when a controller can reuse an already certified goal with fewer motion observations. Compare the full mixed survey with a rule that escalates to it when a shorter check cannot support reuse. [Earlier live comparison](WIDE_TRANSFER_LIVE_MOTION_TRANSPORT_DEVELOPMENT.md)

When an earlier applicable motion chart exists, fit from the first 18 randomized source episodes and check the fitted chart on six independent held-action episodes. A passed chart forecast nominates the archived goal. It needs the same fresh return recheck and independent gain and pressure audit as the earlier release rule. If the chart or goal check fails, retain the original random source and collect the full mixed survey's 12 held-action sources and six new held-action verification episodes. The search obeys the original interaction cap. It can spend extra time on a failed short check. [Repair implementation](wide_transfer/motion_chart_transport_service.py)

Use eight fresh matched draws, 2100900–2100907, in each of the stationary, dynamics, observation, aliased and misdirected laws of the three already disclosed motion families. Use the same arbitrary edit law, operating share, admissions, pressure challenges and withdrawal decisions. [Matched evaluator](wide_transfer/motion_chart_transport_live_development.py)

| Observation edit | Full and escalating early gain | Full and escalating final gain | Full and escalating median clipped recovery | Short-survey approvals |
| --- | ---: | ---: | ---: | ---: |
| Rotating flow | 10.82% / 10.82% | 84.17% / 83.16% | 24,543 / 24,749 interactions | 0 of 8 |
| Articulated trailer | 34.57% / 55.07% | 82.27% / 89.39% | 17,196 / 9,479 interactions | 6 of 8 |
| Nonlinear slosh | 44.44% / 55.25% | 77.09% / 75.68% | 10,776 / 9,552 interactions | 5 of 8 |

The escalating arm took the shorter path on eleven approved draws. It improved cumulative post-edit gain from 39.94% to 52.51% in trailer and from 51.43% to 52.11% in slosh. Both arms returned the same stationary and dynamics gains in all three families. In the flow observation law, the short check ran twice and earned zero short approvals. The two full fits that followed those checks charged more interactions.

All 240 matched arm records reproduced byte for byte and had zero observed raw losses, paid losses and scope failures. Each arm retained one active slosh policy under each of the two adverse laws. The eight-draw cohorts leave the 5% conditional harm bound unresolved. [Complete per-draw data](wide_transfer/motion-evidence-escalation-development-dec14.csv)

An integration smoke test installed the motion survey alongside the checked reply learner. Four disclosed reply histories and one unprotected refusal reproduced all four comparison arms exactly. On one observation-edit draw per motion family, the combined learner earned 75.98% final gain in flow, 89.28% in trailer and 91.69% in slosh. Those three draws produced zero observed raw losses. The smoke test checks that both program types work inside the same protected service. [Combined service](wide_transfer/checked_motion_reply_service.py)
