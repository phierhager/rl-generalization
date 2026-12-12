# Randomize pressure tests throughout service

A metered lease can pass a complete audit and then encounter its first raw loss under an unannounced change. This development study tests whether drawing a protected pressure mode at the start of each service opportunity can make that first loss more likely to happen in a protected episode. It uses fixed diagnostic policies on the already disclosed vehicle crossing, saltwater intrusion, and stochastic consensus tasks. [Earlier lease results](RESULTS.md#do-metered-repair-leases-transfer-to-a-new-policy-class-challenge)

## Limit operational risk using the tested pressure directions

Fix the policy and choose its role before each complete reset. Let $p$ be the probability of ordinary operation, and let $w_s$ and $q_s$ be the probabilities of stratum $s$ under ordinary operation and the randomized protected probe. Conditional on the history and stratum, both roles must share the same distribution of raw consequences. The conditional stratum hazard $h_s$ can change with time and history. Independently verify which strata can incur raw loss and how the reset modes sample them.

For susceptible strata with $w_s>0$, choose the protected mode mixture that maximizes $C=\min_s q_s/w_s$. Given any admissible history, the probability that the next completed episode has an operational raw loss is $p\sum_s w_sh_s$. The probability of a protected raw loss is $(1-p)\sum_s q_sh_s$. The first quantity is at most $p/[p+(1-p)C]$ times their sum. Stop the lease at its first raw loss and sum this inequality over histories that have survived so far. The same ratio bounds the probability of any operational raw loss during the lease. A persistent hazard concentrated in the least amplified stratum approaches equality as the lease grows. [Allocation and bound](wide_transfer/pressure_role_frontier.py)

At a 5% risk target, 80%, 90%, and 95% operation require amplification of at least 76, 171, and 361, respectively. With isolated pressure modes, the optimal probe samples susceptible strata in proportion to their ordinary frequencies. The amplification is the inverse of their total ordinary probability. These are controls on the exposure to a released policy. Its return and the possibility of completing a repair still need independent evidence.

For finite service, let $V_{n,k}$ bound harm with $n$ requests and $k$ leases remaining. Allow an immediate replacement after a protected raw loss. Independently justified stratum limits give $0\le h_s\le u_s$. Set $a_s=pw_s$ and $b_s=(1-p)q_s$. Maximizing separately in each $h_s$ yields

$$
V_{n,k}=V_{n-1,k}+\sum_s u_s\big[a_s(1-V_{n-1,k})+b_s(V_{n-1,k-1}-V_{n-1,k})\big]_+.
$$

Set $V_{0,k}=V_{n,0}=0$. This recurrence permits arbitrarily timed changes consistent with the same reset and hazard limits. A pre-action veto that aborts to the protected reference can reduce the caps $u_s$. The needed accuracy concerns the histories where the action would cause harm. A bound on average reading error alone leaves this directional error unresolved. [Independent recurrence tests](wide_transfer/tests/test_pressure_role_frontier.py)

## Disclosed comparison and follow-up

With either pressure channel able to cause a loss, the three reset catalogues give single-lease operating caps of 83.66–85.14% at 5% risk. When only the response channel can cause loss, they give 95.64–96.16%. With 380 requests and up to three successive leases, the caps under the two-channel assumption fall to 62.65–65.25%. Maintaining 95% operation in that case requires a uniform residual raw loss cap of about 1.38–1.55% in each susceptible stratum. These calculations use the declared reset mixtures and the verified support assumptions. [Calculated frontiers](wide_transfer/pressure-role-frontier-dev.csv)

The initial trial used 128 fresh draws per family and law. The candidate was a fixed diagnostic controller with repeated responses. Each of the three arms used at most 240 candidate episodes and stopped on the first raw loss. The hidden edit clock was drawn independently for each draw. All arms selected roles before resetting. At 95% ordinary assignment, adding pressure probes reduced operational-loss cases across the six adverse conditions from 287 to 115 of 768. Capping operation with the two-channel pressure bound reduced the count to 53 and the realized adverse gain to 12.82% of the payout ceiling above reference, compared with 72.05% under ordinary monitoring. The two adverse laws share draw identities, so these pooled counts are descriptive. In stationary runs the capped arm attained 68.41%, 80.73%, and 83.55% across the three tasks with zero observed raw losses. [Paired pilot](wide_transfer/pressure-role-pilot-dev.csv)

The initial crossing misdirected condition had 14 operational losses in 128 capped trials. A follow-up using the same settings and 512 fresh draws per adverse condition produced rates from 4.10% to 6.45%, with simultaneous upper bounds of 6.70–9.51%. No condition established the empirical 5% bound in that follow-up. In a separate diagnostic, replaying all four strata on common process paths and integrating role and pressure draws exactly gave conditional operational risk of 4.980–5.000% across 72 family-law cases. Applying that calculation to an unseen environment requires independent verification of its pressure contract. [Follow-up counts and bounds](wide_transfer/pressure-role-follow-up-dev.csv) · [Integrated diagnostic](wide_transfer/pressure-role-integrated-dev.csv)

The pilot and follow-up draw records reproduced byte for byte. An independent finite recurrence matched absolute risk on fixed environments with known hazards. [Reproducible procedure](wide_transfer/pressure_role_development.py)
