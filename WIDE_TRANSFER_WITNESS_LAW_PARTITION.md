# A near-oracle decision may require only a partition of the laws

Exact law identification was unnecessary for several decisions in the four disclosed families. One public-information policy cleared a simultaneous 90% gain bound under both stationary and edited brake dynamics. In frequency switching, three response groups covered all five laws at 90%, and every partition with fewer than three groups was ruled out for the fixed witness bank. Laminate also needed three groups. Sheriff needed five at 90%. [Measured partitions](wide_transfer/disclosed-witness-law-partition-partitions.csv)

| Family | Upper bound with one mixture for all five laws | Minimum groups at 80% | Minimum groups at 90% |
| --- | ---: | ---: | ---: |
| Eddy braking | 64.54% | 3–4 | 4 |
| Frequency switching | 35.76% | 3 | 3 |
| Phase-cancelling laminate | 37.23% | 3 | 3 |
| Native Sheriff inspection | 40.94% | 3–5 | 5 |

The 90% brake policy for stationary and edited dynamics was the stationary witness, with a simultaneous lower bound of 94.16% in the worse law. In frequency switching, the command-remapping witness exceeded a 95.40% lower bound in dynamics, objective and command remapping. The stationary and observation laws each required their own policy. For laminate, one policy served stationary and dynamics and another served objective and command remapping, each with a 95.33% lower bound. Different transitions, goals or observation models can therefore share a complete policy. [Responses and charges](wide_transfer/disclosed-witness-law-partition-responses.csv) · [All compatible-law subsets](wide_transfer/disclosed-witness-law-partition-subsets.csv)

Use five fixed law-aware public witnesses in each of the four families, with the same fallback as the candidate-supply diagnostic. For every witness and ordinary law, collect 256 protected returns in each of two disjoint reset cohorts. The first cohort supplies the payoff matrix. In each nonempty subset of laws, solve for the mixture of complete policies that maximizes the worst expected gain in that matrix, assigning one policy at the start of each episode. Validate its expected gain in each law using the second cohort and an inverted bounded-mean test.

Use a separate simultaneous upper bound for each entry from the second cohort. Optimizing over this upper matrix bounds the best possible worst-law gain of every reset mixture in the fixed bank. Allocate 5% error across 100 entry upper bounds and 320 selected-mixture lower bounds. A minimum partition over subsets whose lower bounds clear the target gives a sufficient number of distinct decisions. Subsets whose upper bounds fall below the target cannot be used, which gives the necessary count. The 100 response entries, 124 subset comparisons and eight partition rows reproduced byte for byte over 51,200 complete protected assessment episodes. [Reproduction](wide_transfer/disclosed_witness_law_partition.py)

These bounds apply to a supplied bank and an ordinary-law roster. Some untested policies may work across additional laws. The reported partitions describe how finely the agent would have to distinguish the laws to route to these witnesses. Acquiring that evidence on time and checking for harmful departures are separate requirements. [Registered candidate-supply diagnostic](WIDE_TRANSFER_POSTEDIT_CANDIDATE_SUPPLY_DEVELOPMENT.md)
