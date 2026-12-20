# Measure which native pegging decisions terminal logs identify

The held-out Cribbage service made no ordinary deployments despite a public-information witness that averaged over 99% of oracle improvement. The benchmark's public readings identify a packet and the first peg choice. Its terminal payoff sums the credits of twelve packet-level pairs. A learner can observe most packet identifiers while having little evidence for the particular pair of commands the witness would execute on each. [Held-out results](WIDE_TRANSFER_LIVE_SELECTIVE_SERIAL_RECOVERY_EXTERNAL_RESULTS.md)

Give the offline analyst exact packet identifiers, the physical action pair at each completed lot and the stochastic lot weights. In the disclosed native task let $r_{kij}\in[0,1]$ be the quality of first and second peg commands $i,j$ on packet $k$. The terminal log gives linear equations $Ar=y$ for the bounded payoff table. Minimize the known witness's expected gain over these equations. An alternate table attaining the minimum can reproduce every observed aggregate return without sharing the native payoff structure. Also compute the lower bound that would be available if the same logger observed each lot's individual credit. This controlled comparison grants known reachability, exact reward and the candidate policy.

Use 16 fresh synthetic log cohorts with seeds 2340000–2340015. Each begins with 48 episodes using independent uniform action pairs at each lot. Add 4, 16 or 32 matched protected resets using independent choices, one shared pair per episode, or the fixed native witness. Compare all three at identical reset and interaction counts. The primary check requires at least 80% of the native oracle gain in the lower bound on every cohort after 32 witness-directed resets, and a mean lower-bound lift of at least 30 points over 32 further independent random resets. Record visited packet IDs, observed witness directions, and exact consistency with the terminal logs. Use the native task's public packet and grade distributions in the nominal action law's physical coordinates. [Reproduction](wide_transfer/cribbage_packet_evidence.py)

## Results

After 48 training episodes, the logs covered an average of 182.75 of 192 packet identifiers. Terminal payouts identified a lower bound of just 1.63% of the supplied witness's oracle improvement. Granting individual lot credits instead raised that bound to 28.74%. The latter number reflects how often the logs contained the witness's exact command pair on the corresponding packet. [All 160 cohort results](wide_transfer/cribbage-packet-evidence.csv)

| Evidence after the shared 48-episode fit | Mean lower bound from terminal returns | Mean lower bound with lot labels | Minimum terminal bound across 16 cohorts |
| --- | ---: | ---: | ---: |
| 32 independently randomized episodes | 2.60% | 43.62% | 0.04% |
| 32 episodes with one randomized pair each | 3.64% | 43.55% | 0.42% |
| 32 witness-directed episodes | 85.51% | 89.42% | 82.29% |

All three review designs visited 190.75 packet identifiers on average. Witness-directed trials passed both checks and lifted the mean lower bound by 82.91 points at the same cost of 4,288 review interactions. At 16 witness-directed trials the mean lower bound was 63.15%. The native and alternative payoff tables agreed on all terminal logs to within $2.3\times 10^{-16}$ in normalized credit, and all 160 records reproduced byte for byte. The comparison measures the value of collecting evidence along a specified joint action direction. Native policy discovery and operational harm require their own validation. [Verified development records](wide_transfer/cribbage-packet-evidence.csv) · [Candidate-capacity test](WIDE_TRANSFER_DISCLOSED_CANDIDATE_CAPACITY.md)
