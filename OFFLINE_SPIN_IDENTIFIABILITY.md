# A finite-data limit for offline counterfactual decisions

Two spin objectives share the same observations and physical transitions and reward opposing terminal configurations. For any policy evaluated from a fresh reset without knowledge of the objective, the two expected gains sum to at most one in oracle units. A learner can choose different policies in the two worlds only through evidence that separates their logged trajectory distributions. [Task and objective contrast](WIDE_TRANSFER_PUBLIC_CUE_SPIN_EXTERNAL.md)

Let $P_0$ and $P_1$ be the laws of a logged protected trajectory under the two objectives. Couple the same randomness and logged commands across objectives. The trajectories disagree only if the terminal reward differs. If the probability of disagreement in a paired reset is $q$, the joint coupling for $n$ independent trajectories gives

$$
\operatorname{TV}(P_0^n,P_1^n) \le 1-(1-q)^n.
$$

Let $g_m(\pi)$ denote gain in oracle units in world $m$. When a learner selects $\pi(H)$ from the history $H$, compare both gains under the same history law. Their sum is at most one. Changing the history law for one gain changes its expectation by at most the total variation because $g_m \in [0,1]$. Thus the smaller expected gain across objectives is at most

$$
\tfrac12+\tfrac12\bigl[1-(1-q)^n\bigr].
$$

In 8,192 fresh paired simulations per logging strategy, the neutral logger gave 15 payout disagreements. Forcing only the terminal verification increased this to 84. The same actions and readings preceded the comparison of returns. Using simultaneous 95% one-sided binomial upper bounds for $q$, the corresponding upper bounds on worst-objective gain after 48 offline episodes were 56.75% and 72.90%. Attaining 80% in both laws requires at least 304 episodes under the neutral design or 72 when verification is forced. These are necessary sample sizes under the stated logging laws. A complete policy also needs independent positive-gain and safety evidence. [Exact calculation and paired assay](wide_transfer/spin_offline_information_bound.py) · [Bound table](wide_transfer/spin-offline-information-bound.csv)

This counterexample applies even when the physical transition model is available to the learner. Measuring how candidate interventions separate compatible objectives is useful alongside reporting coverage or motion accuracy. The matched simulator supplies both trajectories for this calculation. With offline data from a single world, a corresponding certificate needs a justified set of alternative laws and evidence that distinguishes the relevant decisions. [Disclosed active composition experiments](WIDE_TRANSFER_SPIN_STRUCTURE_ENGINEERING.md)
