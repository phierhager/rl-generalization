# A matched bank gives different evidence when its bindings stay coherent

In masked parcel sorting, suppose the report grouping has been learned correctly and the three possible labels are independent and uniform. The policy can bind the labels injectively to four commands. Reward is positive only after six correct choices among eight releases. A coherent protected query uses one of the 24 bindings for every release in an episode. A scrambled query draws from the same bank at each release. Averaged over the sampled bank, both have the same probability of a correct command at an individual release. The terminal information differs. [Environment and probe registration](WIDE_TRANSFER_OBSERVED_REPORT_QUERY_DEVELOPMENT.md)

| Query rule | Positive payoff in one reset | At least one positive payoff in eight resets | Expected positive resets out of eight |
| --- | ---: | ---: | ---: |
| Repeat the two-reading command | 1.47% | 11.21% | 0.118 |
| Scramble eight sampled bindings within each episode | 1.04% | 7.38% | 0.083 |
| Test eight distinct coherent bindings | 10.76% | 63.71% | 0.861 |

A binding with $k$ correct labels induces a binomial return test with success probability $k/3$ per release. A sampled bank has a fixed composition of those 24 binding types. A coherent query concentrates accurate assignments together in an episode. The scrambled rule averages over the bank within each episode. The enumeration weights bank compositions by their exact sampling probabilities and integrates the failure probabilities of the eight resets. This is an acquisition forecast for the stated observation law and a correct recovered partition. It leaves the fit, screen and subsequent policy value to the independent comparison. [Exact probabilities](wide_transfer/offline-coherent-query-bank.csv) · [Enumeration](wide_transfer/offline_coherent_query_bank.py)
