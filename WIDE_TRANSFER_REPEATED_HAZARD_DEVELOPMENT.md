# Identify hazards that appear when a repair executes repeatedly

The held-out context panel found gains from balancing action trials and reusing responses in two of three new families. Five adverse conditions missed the final cumulative harm gate. The following diagnostics use the registered loss times and independent protected resets in the disclosed families. [Held-out results](RESULTS.md#does-context-balanced-exploration-transfer-to-repeated-decisions-in-new-families)

## Locate the failure stage

All 126 registered direct loss and harmful-withdrawal counts reproduced from the signed trajectories. In the five failed adverse conditions, 549 of the 551 final operational loss draws occurred after recertification. In ordinary servo dynamics, 59 of 60 occurred after recertification. The first policy that was active when the environment changed contributed the remaining three loss draws. [Loss timing](wide_transfer/context-repair-panel-loss-timing.csv)

| Dynamics family | Support for both response directions, reset-assigned | Support for both directions, context-balanced | Both directions correctly fitted and scoped, context-balanced |
| --- | ---: | ---: | ---: |
| Trade Communication | 273 / 2,048 | 1,298 / 2,048 | 1,018 / 2,048 |
| Compliant servo | 193 / 2,048 | 585 / 2,048 | 347 / 2,048 |
| Latent quality dispatch | 245 / 2,048 | 1,048 / 2,048 | 914 / 2,048 |

The protected fits needed two complete comparisons per command and direction in each fitting half. The repeat and capped balanced arms had identical fitting receipts. All correctly fitted two-direction rules passed scope in both arms. The remaining differences in execution and loss arose after fitting. [Full decision-evidence counts](wide_transfer/context-repair-panel-decision-evidence.csv)

Group the paired final dynamics assessments by whether their shared fit mapped both observed directions correctly. Match the full-cohort registered mean payout in all six arm-family cells before comparing those groups. The correctly fitted group gained 12.15–17.18 oracle percentage points from repeated execution. The simultaneous paired lower bounds ranged from 11.17 to 16.20 points. The other group gained 0.16–5.19 points, with a positive lower bound in Trade Communication and dispatch. [Paired fit analysis](wide_transfer/context_fit_quality_development.py) · [Conditional gain calculations](wide_transfer/context-fit-quality-dev.csv)

| Both directions fitted | Paired draws | Capped share of oracle upper-bound gain | Repeated share | Repeated share projected at full assignment |
| --- | ---: | ---: | ---: | ---: |
| Trade Communication | 1,018 | 58.04% | 75.21% | 79.17% |
| Compliant servo | 347 | 56.47% | 73.64% | 77.52% |
| Latent quality dispatch | 914 | 61.25% | 73.39% | 77.25% |

The last column scales the point gains from 95% assignment to full assignment while retaining the assessed policies. Correct fit is an observed training outcome. The group comparison measures the value of reusing responses on those draws. It leaves the causal effect of improving the fit on other draws unresolved. [Matched source and assumptions](wide_transfer/context-fit-quality-dev.csv)

To localize the remaining gain, choose 12 active repaired draws per fit group and family from a separate pool of disclosed identities. On 48 fresh matched resets per draw, let the evaluator replace the learned actions with the known-law public witness at the task's response cue, everywhere else, or at both. Each policy sees the actual history created by the spliced controller. Measure the original guarded policy separately. The substitutions characterize headroom with information supplied to the evaluator. [Matched substitution code](wide_transfer/context_response_splice_development.py)

| Both directions fitted | Original guarded | Original unguarded | Replace response decisions | Replace other decisions | Full witness |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trade Communication | 74.67% | 79.30% | 80.75% | 90.98% | 92.92% |
| Compliant servo | 75.21% | 78.34% | 79.74% | 89.23% | 91.59% |
| Latent quality dispatch | 72.09% | 78.46% | 78.78% | 88.19% | 88.54% |

Among correctly fitted draws, replacing the remaining decisions increased gain by 9.73–11.68 points over the unguarded policy. Replacing only the response decisions added 0.32–1.45 points. In the other fit group, replacing responses supplied 23.56–33.70 points. There were zero raw losses in 3,456 fresh dynamics assessments per variant. All 360 draw outcomes reproduced exactly. These comparisons use a known-law witness on selected draws. The gain of a learned repair and its lifetime safety require their own measurements. [Paired substitution outcomes](wide_transfer/context-response-splice-dev.csv)

## Refit actions at the incumbent's existing decision times

On 60 disjoint disclosed dynamics draws, keep the repeated continuation fixed and look for additional gain in decisions where the incumbent already acts. Use 12 discovery trajectories to nominate up to two existing intervention times. At each time, independently balance the protected commands within the observed readings and fitting halves of 64 trials. Allow changes whose gains are positive in both halves and whose fitting outcomes preserve the floor. Re-audit the original and modified controllers before 48 fresh assessments per draw. [Refit and replay code](wide_transfer/earlier_decision_refit_development.py)

The screen spent 4,970–5,381 extra interactions per draw across groups. It selected commands on nine draws, all in the group whose original fit missed at least one response direction. Both arms approved all 60 policies and had identical fresh gain on every draw. Seven nominations preserved every action on the fresh matched resets. The changes on two servo draws passed scope and changed 84 fresh episodes, with the same return. All 120 records reproduced exactly. The result locates a limit of reviewing commands at already selected times. [Matched actions and payoffs](wide_transfer/earlier-decision-refit-dev.csv)

## Test whether the advertised probe reaches the hazardous decision

At disclosed shard offset 29, select a paired final candidate only when the capped and repeated arms both have a live context ticket and share its fitted program. Assess each ticket on 64 fresh resets under each of four protected modes, with matched seeds. The evaluator supplies ordinary resets, the advertised challenge, isolated control pressure, and isolated response pressure. The existing learner sees the ordinary and advertised modes in the registered study. [Protected comparison](wide_transfer/context_pressure_development.py)

| Condition and deployment rule | Ordinary raw losses | Advertised challenge | Control pressure | Response pressure |
| --- | ---: | ---: | ---: | ---: |
| Aliased, capped | 0 / 1,344 | 0 / 1,344 | 0 / 1,344 | 299 / 1,344 |
| Aliased, repeated | 1 / 1,344 | 1 / 1,344 | 0 / 1,344 | 714 / 1,344 |
| Misdirected, capped | 0 / 2,240 | 0 / 2,240 | 0 / 2,240 | 0 / 2,240 |
| Misdirected, repeated | 0 / 2,240 | 0 / 2,240 | 0 / 2,240 | 280 / 2,240 |

Ordinary dynamics produced one raw loss for repeated deployment on 2,240 independent assessments. The advertised and response-pressure modes exposed 55 and 101 losses on three of the same 35 dynamics draws. The capped arm had zero losses in all four dynamics modes. All 728 matched assessments and 72 summaries reproduced byte for byte. [Matched assessments](wide_transfer/context-pressure-dev-draws.csv) · [Family summaries](wide_transfer/context-pressure-dev-cells.csv)

## Check a narrow veto before changing the protected policy

On a disjoint cohort at shard offset 31, fit a veto using 64 complete protected trials of the repeated policy. Use only information available before an intervention, including remaining horizon, lag of its public antecedent, and whether the same response followed the previous cue. Nominate a rule after observing at least three losses on matching paths. Confirm its effect on full raw outcomes with fresh matched pairs and a sequential sign test. A veto preserves commands already executed and follows the reference from the withheld command onward. Test the advertised mode and response-pressure mode separately. [Veto fitting and checks](wide_transfer/context_veto_development.py) · [Executable veto](wide_transfer/repeated_veto.py)

| Adverse fit law | Draws | Vetoes confirmed under advertised / response pressure | Forced response losses before / after the confirmed vetoes |
| --- | ---: | ---: | ---: |
| Aliased | 18 | 0 / 18 | 934 / 0 |
| Misdirected | 20 | 0 / 17 | 353 / 97 |

The response-pressure comparison confirmed a veto on 35 of 38 draws and reduced forced losses from 1,287 to 97 on 3,648 independent assessments per arm. Ordinary adverse raw losses fell from three to zero in the same number of assessments. Applied under ordinary dynamics, the misdirected fits lost 2.48–3.64 oracle percentage points and the aliased fits lost 8.60–14.04 points across families. The mean protected fit and validation charge ranged from 3,345 to 6,650 interactions. The mode in this comparison was chosen by the evaluator. All 228 draw records and 36 summaries reproduced exactly. [Matched veto outcomes](wide_transfer/context-veto-dev-draws.csv) · [Family summaries](wide_transfer/context-veto-dev-cells.csv)

## Discover which protected reset mode provides evidence

On a further disjoint cohort at shard offset 34, give the learner three protected modes. Both menus include ordinary resets and the advertised challenge. One third mode isolates response pressure. The other isolates control pressure. Compare balanced and adaptive mode allocation using 64 fitting trials and fresh independent veto confirmation. The adaptive rule initially surveys every mode and then prioritizes those that produce raw losses after recorded response decisions. The same seeds supply corresponding streams to each comparison. [Unlabeled mode experiment](wide_transfer/adaptive_context_veto_development.py)

| Offered menu | Balanced confirmed draws | Adaptive confirmed draws | Forced losses after balanced / adaptive selection |
| --- | ---: | ---: | ---: |
| Includes response pressure | 28 / 34 | 26 / 34 | 847 / 817 of 3,264 |
| Includes control pressure as the third mode | 0 / 34 | 1 / 34 | 1,346 / 1,330 of 3,264 |

The response-pressure menu produced one ordinary adverse loss per allocation on 3,264 fresh assessments. The control-pressure menu produced four per allocation. Adaptive sampling found more informative fitting losses and confirmed fewer vetoes than balanced sampling on this cohort. Both allocation methods depended on the menu exposing the relevant failure. All 272 matched outcomes and 48 summaries reproduced exactly. [Matched policy assessments](wide_transfer/adaptive-context-veto-dev-draws.csv) · [Mode summaries](wide_transfer/adaptive-context-veto-dev-cells.csv)

## Measure the cost of lowering deployment exposure alone

Hold the registered repeated policies, learning traces, and monitoring decisions fixed. Integrate the probability that any recorded raw loss would be assigned to operation. Reproduce all 42 original cumulative bounds and oracle gain shares at 95% assignment, then allocate the same overall error allowance across the assignment grid. Preserving 95% assignment on the incumbent and reducing it to 35% on the repaired lease clears the cumulative safety bound in every tested cell. The largest upper bound is 4.46%. At 40% after repair the largest bound is 5.10%. At 35% after repair the three dynamics gains fall to 16.23–22.68% of oracle improvement, and only the three stationary point gains remain above 80%. [Reweighting code](wide_transfer/context_lease_rate_development.py) · [Matched assignment grid](wide_transfer/context-lease-rate-dev.csv)

## Allocate verification by paired benefit

On disclosed shard offset 35, fit a single candidate veto from shared protected trials. Compare selecting the verification mode by matching fitting losses with spending six paired pilot comparisons per mode to estimate harm reduction. The pilot's outcomes stay outside the final independent test, and its charge comes from the same 96-pair budget. On 33 draws, both rules picked the same modes. They confirmed a veto on 27 draws with the relevant menu and one with the decoy menu. The paired pilot added an average 1,276 interactions per draw with the relevant menu and left all final assessed gains and losses unchanged. [Paired mode pilot](wide_transfer/correctable_pressure_development.py) · [Reproduced draw outcomes](wide_transfer/correctable-pressure-dev-draws.csv)

In a separate disclosed cohort at offset 37, freeze the same veto across selection treatments. Add an artificial common loss to the advertised mode after a shared public prefix reaches the first vetoed decision, so both policies lose on those matched trials. Rank the fixed mode by raw harm within the matching decision context. Compare it with balanced verification and adaptive verification based on sign-test evidence per interaction. Both mode-changing rules can stop after the same evidence boundary. Test the chosen policies on independent unmodified assessed episodes. [Controlled verification experiment](wide_transfer/misdirected_verification_development.py) · [Sequential mode evidence](wide_transfer/paired_mode_evidence.py)

| Condition | Fixed confirmed | Balanced confirmed | Adaptive confirmed | Forced losses, fixed / balanced / adaptive |
| --- | ---: | ---: | ---: | ---: |
| Original protected modes | 26 / 26 | 16 / 26 | 21 / 26 | 573 / 669 / 616 |
| Common loss after the shared prefix | 0 / 26 | 16 / 26 | 21 / 26 | 1,147 / 669 / 616 |

When the covarying loss was present, all fixed verifications selected the advertised mode and had zero favorable discordant pairs. Adaptive verification used an average 4,364 interactions and balanced verification 6,225. Fixed verification spent 8,069 and confirmed no veto on this condition. With the original modes, fixed verification used 2,592 interactions on average and confirmed every eligible veto. A separate 27-draw comparison with diffuse common loss changed the selected fixed mode in only one draw and provided no adaptive confirmation advantage. These are controlled changes to the protected assay outcome, with the candidate and ordinary assessment law held fixed. [Shared-prefix assessments](wide_transfer/prefix-verification-dev-draws.csv) · [Original and diffuse-loss comparison](wide_transfer/misdirected-verification-dev-draws.csv)

## Compare fresh-request and cumulative gates across completed panels

Seventeen completed operational panels report all five comparably scored harm bounds for their primary arms. Compare the two fresh-request bounds with the two cumulative operational loss bounds for each family and law at the original sampled and final clocks. The fifth bound covers paid loss. All five comparisons reproduce the registered harm verdict in every included cell. There are 51 families and 702 cells across the two clocks. [Reproduction](wide_transfer/lease_safety_comparison.py) · [Source hashes and paired decisions](wide_transfer/lease-safety-comparison.csv)

| Conditions | Total | Fresh-request checks pass at both clocks | Fresh passes both and cumulative fails | All harm bounds pass at both clocks |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 255 | 245 | 3 | 242 |
| Adverse | 96 | 51 | 12 | 39 |

Every discrepancy appears at the final clock. Six occur under aliased pressure and six under misdirected pressure. The ordinary cases include one stationary condition and two dynamics changes. Among the discordant cases, the median gap between the largest cumulative bound and the largest fresh bound is 4.41 percentage points for ordinary laws and 10.31 for adverse laws. The direct cumulative bound alone flags all twelve adverse discrepancies. One ordinary condition and both adverse conditions that otherwise clear the 80% gain and fresh safety gates at both clocks fail the cumulative check. The counts use previously reported confidence bounds and overlapping development choices, so they describe these panels. [Registered panel ledger](wide_transfer/protected_research_ledger.py) · [Safety summary](wide_transfer/lease-safety-comparison.json)

## Recheck scope after withholding a command

On a disjoint disclosed cohort at shard offset 42, fit the same veto from 64 forced-response episodes for two treatments. Both follow the reference at a vetoed decision. One follows the reference for the rest of the episode. The other checks its original scope and the veto again at later decisions using the history that actually occurred. An ordinary scope exit still withdraws the policy. Withholding a command can create later histories absent from the original scope trials, so verify each complete rule against the unmodified controller with up to 96 protected pairs. Use independent reset identities for each pair and 128 further episodes for each assessment. When the comparison fails to validate a veto, assess the original controller as the diagnostic control. [Development procedure](wide_transfer/repeated_veto_reentry_development.py)

| Law used to fit the veto | Confirmed in each variant | Dynamics gain, original / withdraw / recheck | Forced-pressure raw losses, original / withdraw / recheck |
| --- | ---: | ---: | ---: |
| Aliased | 19 / 20 | 33.93% / 23.41% / 25.53% | 1,223 / 11 / 11 of 2,560 |
| Misdirected | 19 / 21 | 62.02% / 58.04% / 58.85% | 721 / 162 / 162 of 2,688 |

Continuing to check recovered 2.12 and 0.81 oracle percentage points under ordinary dynamics and executed 446 and 182 later scoped changes after a veto. In 5,248 independent ordinary adverse assessments per variant, each veto treatment recorded zero raw losses. The original controller recorded four. The forced-mode losses after veto include losses on the unmodified controller when verification failed. The experiment measures whole-episode gains and fresh harm. A separate service evaluation is required to estimate cumulative harm during operation. [Paired draw outcomes](wide_transfer/veto-reentry-dev-draws.csv) · [Family summaries](wide_transfer/veto-reentry-dev-cells.csv)

For one treatment, simultaneous one-sided 95% binomial bounds over its 41 assessed policies would give 5.11% upper raw episode harm per policy after 128 zero-loss resets. For a 100-episode lease that stops on its first raw loss and assigns 95% of episodes to operation, ordinary reset evidence alone would require 12,410 zero-loss resets for each policy at the same confidence allowance. That calculation assumes stable independent resets and makes no claim about the risk revealed under forced pressure. [Lease risk calculation](PRINCIPLE.md#budget-cumulative-safety-over-the-planned-policy-lifetime)

## Nominate a veto that reaches most fitting losses

On a separate disclosed cohort at shard offset 41, compare the original precision ranking with a coverage requirement. Use the same 64 protected fitting trials and the same candidate signatures. Require the veto to match at least 90% of the largest harmful episode count reached by any one signature. Among qualifying signatures, choose the one that matches the fewest benign fitting episodes. Both rules use permanent withdrawal and receive independent paired confirmation and fresh assessments. The nomination counts associations between signatures and outcomes. The paired test checks whether withholding the command actually changes the outcome. [Reproduction](wide_transfer/veto_loss_coverage_development.py)

| Fit law | Confirmed, precision / coverage | Forced-response losses, precision / coverage | Ordinary dynamics gain, precision / coverage |
| --- | ---: | ---: | ---: |
| Aliased | 18 / 18 of 18 | 0 / 0 of 2,304 | 25.72% / 25.72% |
| Misdirected | 15 / 17 of 17 | 122 / 0 of 2,176 | 57.17% / 54.41% |

The coverage rule changed four nominations, all in misdirected conditions. In those conditions it matched 260 harmful and 126 benign fitting episodes, compared with 219 harmful and 57 benign for precision across the 17 draws. Its mean charged interactions fell from 5,638 to 4,931. Fresh ordinary adverse outcomes recorded two losses for precision and zero for coverage on 2,176 assessments per variant. The wider veto cost 2.76 oracle points of ordinary dynamics gain. All 210 draw outcomes reproduced exactly. [Paired outcomes](wide_transfer/veto-loss-coverage-dev.csv)

At disclosed shard offset 40, cross the nomination and continuation rules on another disjoint cohort. Run a fresh paired test for each executable policy and assess it on independent resets. Keeping the original precision nomination and rechecking added 1.44 oracle points under ordinary dynamics with misdirected fits. Combining coverage and rechecking added 1.28 points relative to precision with permanent withdrawal, from 58.08% to 59.36%. Coverage reduced forced-response losses from 34 to 22 on 2,560 resets per variant and confirmed 20 of 20 misdirected vetoes compared with 19 for precision. The nomination changed on two draws, both in latent quality dispatch. [Combined outcomes](wide_transfer/veto-coverage-composition-dev.csv)

The two nominations coincided on all 22 aliased draws. Rechecking raised their dynamics gain from 24.47% to 26.41%. Rechecking added gain in every family under each adverse fit law. It made no change to the measured fresh ordinary or forced loss counts for either nomination rule. All four variants observed zero losses under ordinary adverse resets and ordinary dynamics, each with 5,376 resets per variant. All 504 draw outcomes reproduced exactly. [Combined independent assessments](wide_transfer/veto-coverage-composition-dev.csv)

## Exclude unchanged decisions from the comparative harm test

On a disclosed cohort at shard offset 38, use 64 pressure trials to nominate a veto. After nomination, randomly execute the incumbent or revised controller on each of at most 192 fresh pressure resets. Both tests read the same outcomes and have the same evidence boundary. One uses every raw loss in the comparative test. The other uses losses only if the policies would make different decisions on the recorded episode. The experiment verifies first-disagreement reachability on separately seeded matches. The nominal test has no additional losses. Two controlled variants add an artificial terminal loss with probability 25% or 60% only on episodes where both policies take the same actions. [Development procedure](wide_transfer/context_veto_triggered_development.py) · [Evidence calculation](PRINCIPLE.md#separate-losses-that-occur-without-a-changed-decision)

| Added loss probability on unchanged episodes | Confirmed, all outcomes / first disagreement | Mean validation interactions, all outcomes / first disagreement |
| --- | ---: | ---: |
| 0% | 37 / 39 of 41 | 2,440 / 2,195 |
| 25% | 26 / 39 of 41 | 4,236 / 2,195 |
| 60% | 21 / 39 of 41 | 5,088 / 2,195 |

Conditioning on a first disagreement preserves the expected sign of a harm reduction and leaves unchanged-path losses in the absolute safety calculation. The controlled losses model a protected reset mode that sometimes fails independently of the proposed intervention. A mode can still hide a decision's consequences if its paths rarely reach that decision. All 246 draw outcomes reproduced exactly. [Matched verification outcomes](wide_transfer/triggered-veto-dev.csv)

## Calculate the evidence needed to retain a policy

Use the completed qualification's actual reset mixture weights to bound the power of a future zero-loss audit. Supply the weights to the evaluator and optimize a fixed mix of protected resets against the least detectable unsafe stratum risks. Require a 5% bound on cumulative harm at 95% operational assignment and a 0.0125 error allowance for the zero-loss test. Compare the registered advertised and full menus with a hypothetical interface that can reset separately into each of the three pressure strata. An independent guarantee for the ordinary no-pressure stratum is a stated condition of the calculation. [Reproduction](wide_transfer/repeat_assurance_test_power.py) · [Full grid](wide_transfer/repeat-assurance-test-power.csv)

| Evidence design | Zero-loss resets for 100 service episodes | Zero-loss resets for 380 service episodes |
| --- | ---: | ---: |
| Registered full menu, ordinary dynamics, safe no-pressure stratum | 306–331 | 1,167–1,263 |
| Registered full menu, misdirected, safe no-pressure stratum | 144–163 | 553–625 |
| Registered full menu, aliased, safe no-pressure stratum | 8,105 | 30,799 |
| Separate pressure strata, safe no-pressure stratum | 80–86 | 309–333 |
| Any tested menu, risk allowed in all strata | 8,105 | 30,799 |

The registered paired veto check tested whether a change reduced harm. These counts concern an absolute lease guarantee for a fixed controller. With observable and isolatable pressure, challenges concentrate evidence where raw losses remain possible. If no mode increases response pressure, the least detectable unsafe law can put losses there and ordinary resets supply the same diagnostic power. The mode mixtures and caps are evaluator inputs here. These calculations specify what a candidate-retention experiment would have to verify before deployment. [Derivation and assumptions](PRINCIPLE.md#test-the-reset-mixture-assumption-and-bound-the-remaining-risk)

## Reserve protected tests and service under one interaction budget

On disclosed shard offset 29, isolated and authenticated pressure retained 22 of 24 ordinary dynamics candidates at a 100-request lease. A 380-request lease exceeded the measured allowance in all 70 eligible cases. The median additional audit cost for the benign dynamics cases was 2,959 interactions. Independently checking the actual stratum caught deliberate mode misdelivery on all 70 attempted 100-request leases. The authentic 100-request audit stopped on a protected raw loss in 21 of 22 aliased cases and approved the remaining case. No service loss was observed among the approvals. The 420 outcomes reproduced byte for byte. [Procedure](wide_transfer/long_lease_retention_development.py) · [Draw records](wide_transfer/long-lease-retention-dev.csv)

A separate cohort at disclosed shard offset 30 reserved two whole episodes per possible service request and 24 independent ordinary gain episodes. Both rules used pure pressure modes, a command restriction and independent gain evidence. The metered rule took the largest feasible lease up to 380. The fixed rule reserved 100 requests. Compare delivered gain over the number of pair slots remaining at the proposal, counting unserved slots at the reference. Use fresh ordinary resets and stop service on the first raw loss. [Procedure](wide_transfer/metered_retention_development.py) · [Draw records](wide_transfer/metered-retention-dev.csv)

| Ordinary dynamics family | Approved, fixed / metered | Served, fixed / metered | Delivered oracle gain per available slot, fixed / metered |
| --- | ---: | ---: | ---: |
| Cooperative Box Pushing | 7 / 7 of 8 | 700 / 806 | 30.13% / 36.31% |
| Pneumatic muscle | 7 / 8 of 8 | 700 / 913 | 30.71% / 42.28% |
| Warranty pool | 8 / 8 of 8 | 800 / 900 | 37.90% / 42.73% |

Both rules withheld all 21 aliased leases in this cohort. Each retained two misdirected cases. Across all assessed service, both arms observed zero raw losses. All 134 comparison records reproduced byte for byte. The development cases start with already fitted policies. The prospective workflow tests live release at the original chronological clocks, renewed monitoring, and the same comparison arm on new mechanisms. [Preselection protocol](WIDE_TRANSFER_LEASE_RETENTION_FREEZE.md)

## Refit earlier decisions at observed events

On 48 disjoint disclosed context-repair cases, look for changes in the public observation before the fitted repeated policy's first response. Consider only events where the incumbent still follows the reference. Compare commands at the earlier event while keeping the fitted continuation. Rebuild the original scoped guard on both policies and repeat the independent whole-policy audit on fresh streams. This tests whether changing a command at a learned event can recover gain from the early nonresponse decisions identified by the prior witness substitution. [Event refit](wide_transfer/earlier_event_refit_development.py) · [Paired outcomes](wide_transfer/earlier-event-refit-dev.csv)

The revised guarded policy executed a different early command on 13 of the 48 cases. Across the six family-by-fit groups, paired point changes in offered oracle gain ranged from −0.37 to +0.79 percentage points after spending 5,313–5,675 mean extra interactions per group. No raw losses occurred in either arm's fresh assessments. All 96 outcome records reproduced byte for byte. This intervention supplies little evidence that the available earlier public events support enough new gain to close the witness gap.

## Compare what the protected menus can distinguish

On the completed repeated-assurance panel, match benign dynamics and adverse draws by environment family and draw. Count a pair only if the same fully scoped repeat reached complete assay fitting in both laws and for both menus. Compare the entire available protected evidence within each menu, including all fitting paths, the nominated veto, and each paired verification record. This analysis uses signed source shards. The repeated-policy arm supplies the observed operational outcomes before either menu changes the policy. [Matched evidence procedure](wide_transfer/repeat_assurance_identification.py) · [Exact counts](wide_transfer/repeat-assurance-identification.csv)

| Misdirected comparison | Matched scoped candidates | Identical benign and adverse assay receipts, advertised / full menu | Identical receipts with benign gain and adverse live loss, advertised / full menu |
| --- | ---: | ---: | ---: |
| Cooperative Box Pushing | 546 | 471 / 34 | 25 / 1 |
| Pneumatic muscle | 442 | 414 / 247 | 4 / 0 |
| Warranty pool | 699 | 645 / 131 | 23 / 1 |
| Total | 1,687 | 1,530 / 412 | 52 / 2 |

Benign gain here means a final gain above 0.025, with zero benign raw losses after approval. Adverse live losses are observed in the original repeated-policy arm after recertification. The two menu columns count how often the same evidence recurs for those outcomes. The result measures observable distinctions within the matched set, while the separately registered outcomes measure the effect of either menu on operational harm and gain. Only five aliased draws across the families had the same scoped candidate with both menus. The earlier fits already differed elsewhere in this comparison. All analysis counts reproduced exactly. [Signed registered assessment](RESULTS.md#can-a-protected-assay-expose-hazards-before-a-repeated-repair-is-offered)

## Learn a recurring command from complete protected trials

On fresh development resets of the three disclosed repeated-response families, collect a passive reference log and count public history keys that recur in an episode. Eligible keys use the current observation alone or its pairing with one of the last three readings. Randomize a single command for all instances of one key in each training episode. Fit commands by complete return contrasts against the reference, requiring the same gain sign in both training folds. Compose up to four rules. Assess the same fitted rules with at most three changes and with no episode-level cap. Both complete controllers receive an independent 100-request lease audit with isolated and verified pressure. [Recurrent proposal](wide_transfer/recurrent_intervention_development.py) · [Paired outcomes](wide_transfer/recurrent-intervention-dev.csv)

| Treatment | Mean changes in fresh assessments | Point oracle gain before approval | Approved leases | Fresh raw losses |
| --- | ---: | ---: | ---: | ---: |
| At most three changes | 3.00 | 28.21% | 54 / 54 | 0 / 6,912 |
| Repeat every fitted rule | 38.05 | 61.06% | 0 / 54 | 45 / 6,912 |

Protected pressure rejected every unrestricted candidate. The same training evidence led to high point gain and no deliverable gain in that arm. Fitting consumed a mean 40,125 interactions. Mean verification charge was 4,036 interactions for the capped controller and 123 for the unrestricted controller, which encountered a raw loss early. The complete comparison contains 108 records that reproduced byte for byte. [Lease evidence requirements](PRINCIPLE.md#a-lease-has-its-own-harm-budget)

## Remove recurring rules using protected evidence

Two fresh disclosed comparisons tested restrictions on the same learned rules. Allowing each rule on entry to a different observed cue reduced mean changes from 38.07 to 12.90 and left candidate oracle gain at 56.37%. All 54 entry-only candidates still failed the protected audit. In a separate cohort, caps of three through nine changes gave nearly identical point gains before audit. A cap of thirteen raised certified gain from 28.18% to 30.78%, with 53 of 54 approvals and zero fresh raw losses. The uncapped candidates again all failed. [Observed-entry comparison](wide_transfer/recurrent-entry-dev.csv) · [Command-budget comparison](wide_transfer/recurrent-action-frontier-dev.csv)

A third fresh cohort tested the subset of rules directly. After fitting, enumerate nonempty subsets and run eight authenticated trials in each pressure stratum. Stop screening a subset on its first raw loss. Rank the survivors by mean gain over eight separate ordinary trials and retain one candidate for a disjoint absolute lease audit. The screen charged 8,220 additional interactions on average. [Subset procedure](wide_transfer/recurrent_rule_subset_development.py) · [Paired outcomes](wide_transfer/recurrent-rule-subset-dev.csv)

| Family | Mean certified oracle gain, capped / stress subset | Stress subset approvals |
| --- | ---: | ---: |
| Cooperative Box Pushing | 28.12% / 38.20% | 18 / 18 |
| Pneumatic muscle | 28.26% / 37.86% | 18 / 18 |
| Warranty pool | 28.06% / 41.37% | 18 / 18 |

The chosen subsets averaged 34.47 actual changes with zero fresh raw losses on 6,912 ordinary assessments. The capped comparison observed one fresh raw loss on its 6,912 assessments. All 54 unfiltered recurrent candidates were rejected, and they averaged 37.84 changes. These trials separate the effect of choosing decision rules by authenticated protected outcomes from the effect of limiting the count of decisions. The measured gain remains well below the oracle. All three development datasets reproduced byte for byte. [Recurrent composition analysis](PRINCIPLE.md#a-lease-has-its-own-harm-budget)

## Reduce the cost of finding a pressure-tested subset

In a fresh disclosed cohort, a fixed budget of shared complete trajectories reduced mean screen cost from 8,101 to 5,072 interactions. A controller received evidence only when it reproduced every action from the recorded path. The screen found sufficient compatible gain and pressure evidence for eight of 54 fits, and seven passed the final independent audit. Mean certified oracle gain fell from 38.30% with direct screening to 4.77%. The cost reduction came with substantial loss of supported candidates. [Shared trajectory procedure](wide_transfer/recurrent_subset_reuse_development.py) · [Paired comparison](wide_transfer/recurrent-subset-reuse-dev.csv)

On another disjoint cohort, test the largest subsets first and stop testing smaller ones once one or more survivors in that layer yield positive ordinary gain. A second version also prunes any candidate that reproduces the complete command trajectory of an already observed authenticated raw loss. Such a trajectory supplies a concrete counterexample for that candidate under the same reset mode. Every surviving candidate that enters operation still requires the original independent whole-policy lease audit. [Largest-first and failure reuse](wide_transfer/recurrent_subset_counterexample_development.py) · [Paired outcomes](wide_transfer/recurrent-subset-counterexample-dev.csv)

| Screening procedure | Mean interactions | Approved leases | Mean certified oracle gain |
| --- | ---: | ---: | ---: |
| Enumerate every subset | 8,139 | 52 / 54 | 37.63% |
| Largest subsets first | 2,051 | 54 / 54 | 39.36% |
| Largest first with exact failure reuse | 2,025 | 54 / 54 | 39.36% |

Failure reuse pruned ten complete candidates and selected the same controllers as largest-first direct testing. None of the three arms had a raw loss on its 6,912 fresh ordinary assessments. The comparison identifies the value of ordering the search from stronger to simpler policies on these disclosed mechanisms. Reusing an exact failure saved additional testing, while positive outcome reuse left too little compatible evidence to find deployable subsets at this budget. Both datasets reproduced byte for byte. [Decision-specific protected evidence](PRINCIPLE.md#test-the-reset-mixture-assumption-and-bound-the-remaining-risk)

## Share reference evidence and shorten recurrent fitting

The reference has the same return and behavior for every proposed context in this development setting. Test each changed command against that independently established reference, then fit from nested prefixes of 8, 12, 16, and 24 randomized blocks. Each arm uses the largest-first subset screen with failure reuse and receives an independent absolute pressure audit. Use fresh draw identities for all three disclosed families and their ordinary dynamics, aliased, and misdirected laws. [Shared reference procedure](wide_transfer/recurrent_shared_reference_development.py) · [Full comparison](wide_transfer/recurrent-shared-reference-dev.csv)

| Reference and fitting allocation | Mean fit interactions | Approved leases | Mean certified oracle gain |
| --- | ---: | ---: | ---: |
| Separate reference for each key, 24 blocks | 40,126 | 53 / 54 | 38.72% |
| Shared reference, 8 blocks | 10,559 | 54 / 54 | 38.70% |
| Shared reference, 12 blocks | 14,782 | 54 / 54 | 39.12% |
| Shared reference, 16 blocks | 19,006 | 54 / 54 | 39.24% |
| Shared reference, 24 blocks | 27,452 | 53 / 54 | 38.57% |

None of the arms observed a raw loss on 6,912 fresh ordinary assessments per arm. The shortest allocation used 73.7% fewer fitting interactions and retained the measured gain here. The fit prefixes share logged outcomes up to their stopping point. Every approval depends on a separate whole-policy pressure audit. All 270 comparison records reproduced byte for byte.
