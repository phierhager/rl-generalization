# How much evidence can arrive before reliable recovery

Consider two regimes after an unannounced change. A candidate can earn oracle-scale gain in a favorable regime. In an outside-class regime the rule must withdraw it, with probability of an active certificate at the recovery deadline at most \(\delta\). The protected probe and confirmation interface determines the distribution of histories available by that deadline \(\tau\). Let \(P_+^\tau\) and \(P_-^\tau\) be those history distributions, including the learner's randomization. Write \(A\) for an active certificate at the deadline and \(m\) for the highest attainable normalized gain under the operating mixture.

Since certificate status is a function of the available history, \(P_+^\tau(A)\le P_-^\tau(A)+\lVert P_+^\tau-P_-^\tau\rVert_{\mathrm{TV}}\). Fallback has zero improvement. Consequently the expected gain in the favorable regime is at most

\[
m\min\!\left(1,\,\delta+\lVert P_+^\tau-P_-^\tau\rVert_{\mathrm{TV}}\right).
\]

The argument applies to adaptive experiments and early stopping. The measured release constraint can be a raw-harm requirement when release always harms in the adverse regime. It can also be the explicit adverse-withdrawal requirement used in the repository. Suppose the last \(a\) interactions are reserved for confirmation with the same outcome law in each regime, conditional on the preceding history. Then only the evidence available by \(\tau-a\) increases the history distance. Informative confirmation can increase that distance directly.

## A sharp finite case

Suppose completed protected experiments give a publicly recognizable witness with the same probability \(q\) in both regimes. On a witness the regime is known. Otherwise the two distributions agree. After \(n\) independent completed experiments, the indistinguishable mass is \(s=(1-q)^n\). The total variation distance is \(1-s\). Deploying on favorable witnesses and releasing with probability \(\min(1,\delta/s)\) on shared histories attains the bound in this pair when release earns \(m\) in the favorable regime. A verification method that certifies only on favorable witnesses gives gain \(m(1-s)\) and zero releases in the adverse regime.

At the repository's 95% operating assignment and 5% adverse-release bound, achieving 80% of oracle gain requires total variation of at least 79.21%. Achieving 90% requires at least 89.74%. In a reduced dual-service experiment that records only the sufficient overlap witness, the exact worst-law uniform witness rate of 7.22% requires 21 completed experiments for the 80% ceiling and 31 for the 90% ceiling. Fixed late commitment in that same reduced experiment requires one. These are limits for the reduced protocol. The full trajectory may carry other evidence and the learner must first discover a reliable overlap interval. [Original evidence limit](ONLINE_PROTOCOL.md) · [Exact witness rates](OFFLINE_OVERLAP_GOAL_WITNESS.md)

The bound distinguishes three sources of slow recovery that have different experimental remedies. Histories can be observationally identical under the protected interface. Informative outcomes can also exist but arrive after the early deadline. Finally, once a suitable candidate has been identified, a fresh confirmation can consume enough of the deadline that no improvement is offered yet. The disclosed outcome after a reply recoding illustrates the third source. Checking an archived binding raised early gain from 0% to 45.45%, and a separate short-survey comparison raised early gain from 70.75% to 88.34% without changing late gain. The studies did not estimate total variation directly. [Disclosed live measurements](WIDE_TRANSFER_CHECKED_OVERLAP_DEVELOPMENT.md)
