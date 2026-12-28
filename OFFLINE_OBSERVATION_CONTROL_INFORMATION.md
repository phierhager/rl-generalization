# A sensing action can change decision value while leaving report marginals unchanged

At each of $L$ decisions, a hidden binary goal is fair. Either of two sensing actions produces a fair binary report. The useful sensor agrees with the goal with probability $0.5+\rho$. The other sensor supplies an independent fair report. The two laws exchange the sensors. The agent can follow or oppose the report, and the only payoff is the fraction of correct decisions at the end. Public sensor readings alone have the same law under both worlds. A final command chosen independently of the report also has success probability one half under both worlds. The distinguishing evidence is the interaction between the sensing action, the response to its report and the terminal reward. [Exact model and likelihood](wide_transfer/offline_observation_control_information.py)

Compare four logging strategies with the same marginal distribution of sensing and response choices at each decision. Resample both choices at every decision, keep only the sensing action fixed in an episode, keep only the response rule fixed, or draw both at the start and retain them for the episode. Conditional on the logged counts of each of the four combinations, the terminal success count is the sum of three independent binomials with probabilities $0.5+\rho$, $0.5-\rho$ and $0.5$. The relevant counts differ between the two laws. Enumerating the logged counts and complete payoff distribution gives exact information and the most powerful one-episode test with 5% false rejection of the reference law.

| Decisions | Assignments retained | KL from terminal payoff | Share of decision-feedback information retained | One-episode test power |
| ---: | --- | ---: | ---: | ---: |
| 16 | Neither | 0.0870 | 6.42% | 11.80% |
| 16 | Both | 1.3557 | 100.00% | 49.83% |
| 64 | Neither | 0.0870 | 1.60% | 11.78% |
| 64 | Sensing action | 0.0949 | 1.75% | 12.05% |
| 64 | Response rule | 0.0868 | 1.60% | 11.78% |
| 64 | Both | 5.4227 | 100.00% | 95.23% |

The table uses useful-sensor accuracy 70%. Under a fixed sensing and response pair, the terminal count is sufficient for the distinguishing effect. With independent reassignments, the course payoff aggregates together evidence with opposing signs. This preserves nominal action coverage and can erase most of the evidence about how to act. All forty exact records reproduced byte for byte. The calculation uses two specified laws and a terminal aggregate. The native inspection task has a related dependency between an early sensing action and its use at the final decision, with independent current-policy certification still required. [Exact comparison](wide_transfer/offline-observation-control-information.csv) · [Native inspection analysis](OFFLINE_NATIVE_INSPECTION_INFORMATION.md)
