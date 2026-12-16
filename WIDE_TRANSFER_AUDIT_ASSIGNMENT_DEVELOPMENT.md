# Allocate protected audit trials to the unresolved evidence

The held-out prefix protocol uses an equal assignment probability for a fixed candidate and its reference. On the disclosed cue-role panel, first-disagreement harm often needs more evidence than gain. A candidate-weighted probability can deliver those observations faster. It also makes the gain test less sensitive when the reference has variable returns or the improvement is small. [Existing prefix protocol](WIDE_TRANSFER_PROTECTED_PREFIX_FREEZE.md)

## Preserve the same decision thresholds

Choose a probability $p_t$ of assigning the candidate before the reset. Let $A_t$ indicate this assignment, $D_t$ indicate a first disagreement, $Y_t$ be raw return, and $c$ be the fixed retreat value. The gain score is

$$
Z_t=D_t\left[\frac{A_t(Y_t-c)}{p_t}-\frac{(1-A_t)(Y_t-c)}{1-p_t}\right].
$$

Assignment is independent of reaching the common-prefix disagreement. Under a stable reset law, the expectation of $Z_t$ conditional on prior observations is the complete candidate's gain over the reference. For raw returns in $[0,1]$, a predictable lower bound on $Z_t$ is $L_t=-\max(c/p_t,(1-c)/(1-p_t))$. The gain test uses factors $1+\lambda (Z_t-g)/(g-L_t)$ at the same gain target $g=0.02$ and mixing weights as the original prefix test. Each factor is nonnegative and has conditional expectation at most one under the gain null. The marginal and exposure-conditional harm tests keep their original factors, 5% limits, and 0.0125 audit allowance. Candidate assignment may depend on earlier completed episodes. The candidate, reference, and current reset law must remain fixed during the audit. [Implementation](wide_transfer/gain_allocation.py)

Compare balanced assignment, fixed 80% candidate assignment, and a rule that uses 80% whenever the gain test currently clears its threshold. Otherwise the adaptive rule uses 50%. Each method stops at its first joint certificate or its preserved audit reserve. The experiment uses the stored guarded candidates from the first 48 strided draws of the disclosed cue-role panel and fresh matched reset and assignment streams. Candidate fitting, scope checks, and original archive outcomes are fixed. This replay measures audit progress and protected raw losses. It does not model downstream policy use or withdrawal. [Reproduction](wide_transfer/gain_allocation_development.py) · [Original-law cells](wide_transfer/gain-allocation-dev.csv)

## Disclosed audit outcomes

All 132 retained dynamics candidates earned a certificate under all three methods. Fixed 80% assignment reduced the median audit charge by 37.0–37.8% across the families. The adaptive assignment reduced it by 33.2–33.3%. Both increased the number meeting the archived sampled clock from 124 to 132. Zero dynamics audits recorded a raw loss. The stronger candidate allocation produced lower gain bounds at release while reaching the same harm threshold.

| Dynamics family | Retained | Median interactions, balanced / 80% / adaptive | Sampled certificates, balanced / 80% / adaptive |
| --- | ---: | ---: | ---: |
| Sheriff | 43 | 8,815 / 5,547 / 5,891 | 42 / 43 / 43 |
| Capillary wetting | 47 | 8,756 / 5,500 / 5,852 | 47 / 47 / 47 |
| Crystal growth | 42 | 9,045 / 5,625 / 6,030 | 35 / 42 / 42 |

Under the ordinary misdirected law, the two weighted methods increased sampled certificates from 111 to 125 on 128 retained candidates. Protected raw losses rose from three to eight. The independent physical payout floor held throughout. A held-out comparison must measure early availability and both operational harm bounds together.

## Change the limiting evidence

Scale each raw return's deviation from retreat by 0.2 while preserving the raw harm indicator. Under this weaker improvement, fixed 80% assignment certified 110 of 132 dynamics policies and the balanced and adaptive allocations each certified 132. The adaptive method reduced median interactions by 18.6–21.5% and met the sampled clock in all 132 dynamics cases, compared with 124 balanced and 102 fixed weighted certificates. A fixed preference for candidate evidence can lose approvals when gain is the limiting test. [Weaker-gain cells](wide_transfer/gain-allocation-weak-dev.csv)

Force the second fault in the disclosed misdirected law. Test separately whether either raw harm probability exceeds 5%. Each test uses factors $1+\lambda(H_t-r)/r$, with $r=0.05$ and $H_t$ the corresponding raw loss indicator on eligible candidate episodes. Stop when either passes at half the 0.0125 false-rejection allowance. The gain and harm acceptance tests remain in place. [Forced-risk cells](wide_transfer/gain-allocation-forced-dev.csv) · [Early rejection results](wide_transfer/gain-allocation-forced-reject-dev.csv)

On the 128 retained forced misdirected candidates, adaptive assignment stopped 76 audits for high raw harm and certified 24, the same certificate count as without early rejection. The early stop reduced protected raw losses from 3,701 to 1,697, a 54.1% reduction. Balanced assignment with early rejection incurred 1,340 losses and certified 23. On the corresponding ordinary resets, the rejection test never stopped an audit and the approval counts and interaction charges were identical to the original comparison. The tested outcome remains protected by the verified payout floor. [Ordinary resets with early rejection](wide_transfer/gain-allocation-ordinary-reject-dev.csv)

An independent 1,024-reset assessment per forced misdirected policy classified 101 candidates above the 5% raw harm limit, 24 within it, and three unresolved, using simultaneous marginal and exposure-conditional bounds. None of the three assignment rules certified any of the 101 above-limit policies or the three unresolved policies. The adaptive rule recovered all 24 policies whose independent upper bounds cleared the limit. [Independent risk assessment](wide_transfer/gain_allocation_risk_development.py) · [Matched audit and assessment cells](wide_transfer/gain-allocation-independent-risk-dev.csv)

## Replay a complete repair cycle

Run 16 matched reset identities per disclosed family and law under the full learner and its common-rate withdrawal monitor. The first arm uses balanced sequential certification. The second uses adaptive allocation with early unsafe rejection. The third also screens four possible cues and uses the partly filled budget rule when the original follow-up reserve is unavailable. All arms share the initial training, first alarm, predecessor policy, interaction limit, and 95% operational assignment. The replay evaluates the active controller on independent requests at both recovery clocks. [Closed-loop reproduction](wide_transfer/allocated_repair_closed_loop_development.py) · [Cue-role assessments](wide_transfer/allocated-repair-closed-loop-dev.csv)

| Dynamics family | Sampled point oracle share, balanced / adaptive / wider | Final point oracle share, balanced / adaptive / wider |
| --- | ---: | ---: |
| Sheriff | 70.31% / 74.97% / 75.21% | 70.31% / 74.97% / 75.21% |
| Capillary wetting | 56.57% / 60.53% / 61.72% | 60.53% / 60.53% / 61.72% |
| Crystal growth | 58.59% / 61.89% / 68.06% | 61.89% / 64.51% / 68.06% |

Adaptive assignment saved a mean 2,913–3,011 interactions in the full scope and audit stage across the three dynamics conditions. Both changes together put an approved repair at the sampled clock on all 48 dynamics draws, up from 44. The wider fit improved final point gain in all three families. One misdirected Sheriff draw incurred a raw operational loss with adaptive assignment alone. The combined arm recorded no fresh or operational raw losses in these six small cells and incurred no paid losses. Its point gains remained below 80% after the dynamics changes.

Repeat the comparison on the previously disclosed Reconnaissance Blind Chess, kite trim, and bond percolation families. The combined arm increased sampled dynamics point oracle gain by 3.90, 4.61, and 8.51 percentage points. Its final shares reached 64.71%, 65.42%, and 74.48%. It had an active repair on all 48 dynamics draws at the sampled clock, up from 46. A misdirected bond percolation draw incurred one raw operational loss with the combined method. Independent evaluation recorded no fresh raw losses and no paid losses in the six replicated cells. Across both panels, the direct learner reproduced all reported draws and aggregate results byte for byte from the same reset streams. [Earlier-panel assessments](wide_transfer/allocated-repair-closed-loop-composition-dev.csv)
