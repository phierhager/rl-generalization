# Reuse a reference harm bound only while its scope is current

Suppose a protected comparison can run candidate and reference on the same stochastic case. Absolute candidate harm satisfies

\[
p_\pi = p_b + P(H_\pi=1,H_b=0)-P(H_\pi=0,H_b=1).
\]

When a separate verified bound on \(p_b\) still applies, the paired audit only needs to bound the change in harm. Estimate the discordance probability and the conditional fraction of discordances that favor the reference. Their product with the signed fraction bounds the change. Use simultaneous exact binomial intervals and maximize the signed product over those intervals. An alternative keeps only added harm, which gives a simpler upper bound without benefiting from avoided harms. [Implementation](wide_transfer/paired_harm_transport_development.py)

Compare five methods at the same total protected rollout count. The direct method spends every rollout on candidate harm. Paired methods spend half on the reference. Two methods use a separately supplied current reference cap and use the direct audit when that cap is unavailable. A comparison uses an historical cap in every law, and another estimates the reference margin from the same paired samples. These are fixed-budget audits of a single candidate. Their output is a harm bound, with the gain test left to independent evidence.

| Fault law at 2,048 rollouts | Direct release | Current cap with added harm only | Current cap with signed harm |
| --- | ---: | ---: | ---: |
| Both policies share a 4% fault | 65.8% | 100.0% | 100.0% |
| Candidate adds 0.4 points of fault risk | 32.2% | 61.0% | 41.7% |
| Candidate avoids 2.5 points of known reference risk | 81.9% | 0.0% | 27.4% |
| Independent faults, both at 4% | 65.9% | 0.0% | 9.0% |

When a shared fault shifted from 4% to 7.2%, the reference and candidate still agreed on every paired fault observation. Reusing the stale 4% cap released all 8,192 unsafe cases at 1,024 rollouts. The methods requiring a current cap used their direct audit in that law and released zero. Estimating the reference margin from the current pairs avoided the stale-cap failure, with 11.5% release in the ordinary shared-fault law at 2,048 rollouts. Paired evidence measures a change in risk. Efficient reuse needs a valid current bound on the risk both policies share. The development fixture supplies that bound where available. All 210 aggregate records reproduced byte for byte. [Complete power comparisons](wide_transfer/paired-harm-transport-development.csv)

## Compare against a joint likelihood test

A single test can combine the four paired outcomes. Its composite null requires candidate harm of at least 5% and reference harm within the current cap. Divide a normalized mixture likelihood by the maximum likelihood in that null. Under any valid null the resulting ratio is bounded by the corresponding mixture likelihood-ratio martingale. The test can stop at a fixed or adaptive look when the ratio reaches 20. The claim requires independent matched cases and a current reference cap. The mixture gives fixed mass to shared, one-sided-discordance and unrestricted distributions. Independent constrained optimizations matched 151 evaluations of the profile likelihood. [Joint implementation](wide_transfer/paired_harm_likelihood_development.py)

On a fresh simulation stream, both the joint test and the simple signed bound released all shared-fault cases by 1,024 rollouts. At 2,048 rollouts, the joint test passed 1.64% of small-extra-harm cases versus 41.46% for the signed bound, and 7.36% of avoided-harm cases versus 27.08%. The direct audit reached 31.35% and 81.16% in those cases. Flexible joint modeling and a valid sequential test still required more evidence for these particular alternatives. When the reference cap was stale after a shared shift, the joint test released all 8,192 harmful cases by 1,024 rollouts. Requiring the bound to be current preserved the direct-audit behavior in that law. All 168 aggregate records reproduced exactly. [Likelihood comparison](wide_transfer/paired-harm-likelihood-development.csv)

## Reweight an authenticated hazard scope after the observations change

A reference cap can sometimes be recomputed from a verified conditional cap in each of two pressure strata. Let \(w\) be the current share of the higher-risk stratum, and let \(a\) and \(b\) be the probability of a public report in the high and low strata. The public report rate is \(z=b+(a-b)w\). A checked orientation with simultaneous confidence bounds yields \(w\le (U_z-L_b)/(L_a-L_b)\) when \(L_a>L_b\). If the reverse orientation is verified, use the complemented report. Multiply the resulting stratum weights by the conditional risk caps, then add the paired upper bound on added harm. Use a direct audit when the orientation remains unresolved or the current conditional caps lack independent verification. Each public report costs two interactions and each complete return evaluation costs 152. [Reweighting experiment](wide_transfer/reweighted_reference_scope_development.py)

At 262,144 available interactions, checked reweighting released 97.1% of ordinary mixtures and 96.7% of recoded ordinary mixtures. Direct certification released 86.9% and 87.3%. At 131,072 interactions the direct audit had higher release power in both conditions. Reusing the old detector in the recoded high-risk mixture released all 8,192 unsafe simulations at 262,144 interactions. Checking the current orientation released zero. If the conditional hazards changed while the report remained predictive of the stratum, updating the map and blindly keeping the caps still released 7,989 of 8,192 unsafe cases. Requiring the current conditional caps to be verified sent that law to the direct test, which released zero. The result separates verifying the measurement map from verifying the link between the measured stratum and harm. All 140 aggregate records reproduced exactly. [Reweighting records](wide_transfer/reweighted-reference-scope-development.csv)
