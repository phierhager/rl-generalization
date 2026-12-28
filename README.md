# Offline RL generalization

When can a policy trained on offline trajectories improve by taking actions absent from the log? This project measures the frontier between policy displacement and reliable gain over a reference policy. The first experiment varies action coverage, source-to-target transfer, plan duration, and search budget. The second tests whether planning around interactions between deviations can move the frontier outward. [Initial protocol](PROTOCOL.md) · [Follow-up protocol](BLOCK_PROTOCOL.md) · [Results](RESULTS.md)

For delayed noisy replies, some logging patterns leave distinct decoders observationally equivalent despite covering each channel and action. An exact comparison measures how joint readouts change the identification budget and bounds the best decision quality when two decoders give the same offline evidence. [Reply identification analysis](OFFLINE_REPLY_IDENTIFICATION.md)

## Online generalization study

The online study tests whether a learner can use protected probes to resolve uncertainty about the decisions that matter. It learns predictive states from interaction, validates frozen controllers against a fallback, and compares their returns with an exact oracle in held-out tasks. [Protocol and acceptance criteria](ONLINE_PROTOCOL.md)

```bash
python -m pip install -r confirmatory/requirements-core.txt
python -m unittest discover -s online_study/tests -v
python -m online_study --stage smoke --output-dir results/online-smoke
```

The `online` GitHub Actions profile freezes the development prior, evaluates the registered seed shards, and publishes the gate report and frozen data. [Workflow runs](https://github.com/phierhager/rl-generalization/actions/workflows/frontier.yml)

Follow-up workflows test certificate renewal, repeated subplans, and interventions on productive action sequences. The registered results cover controlled stationary learning and recovery, transfer to generated FrozenLake maps, and recovery after relocating the goal. [Controlled results](RESULTS.md#learning-by-composing-observed-transitions) · [External results](RESULTS.md#transfer-to-generated-gymnasium-frozenlake-maps)

The wide-transfer study seals each learner and its recovery rules before testing unfamiliar simulator families. Its panels test predictive-state planning, evidence allocation, typed observation portfolios, outcome floors, and repair under action remapping. [First panel](WIDE_TRANSFER_PANEL.md) · [Second panel](WIDE_TRANSFER_EVIDENCE_PANEL.md) · [Third panel](WIDE_TRANSFER_TYPED_PANEL.md) · [Fourth panel](WIDE_TRANSFER_ENVELOPE_PANEL.md) · [Fifth panel](WIDE_TRANSFER_TRANSPORT_PANEL.md)

In the compiled external ledger, 21 of 405 qualifying conditions meet the registered 80% gain and required 5% harm bounds. Counting the first assessment per family gives 18 of 395 conditions across 79 families. Among the 33 families evaluated at both recovery clocks, zero cleared the joint target under all five laws. CarRacing cleared the 90% gate stationary and the 80% gate after command remapping. Liar's Dice cleared the 80% gate stationary, under altered opponent dynamics, and after a changed goal. Oshi Zumo cleared it under altered opponent dynamics. Pig and orbital rendezvous each cleared the harm bounds in all five laws and fell below the gain target at both clocks in every law. Energy harvesting cleared the 80% and harm gates at both clocks stationary and after changing dynamics. [Complete results](RESULTS.md#joint-targets-across-completed-external-conditions) · [CarRacing qualification](RESULTS.md#complete-held-out-carracing-qualification) · [Pig qualification](RESULTS.md#complete-held-out-pig-qualification) · [Orbital qualification](RESULTS.md#complete-held-out-orbital-rendezvous-qualification) · [Energy harvesting qualification](RESULTS.md#complete-reservation-contact-and-communication-qualification) · [Decision and safety principles](PRINCIPLE.md)

The protected-policy ledger covers 2,055 first-assessment conditions across 411 families and 121 studies. The joint 80% gain and 5% harm target passed at both late clocks in 328 conditions, and the joint 90% target in 91. One study met every qualification requirement. In the latest panel, all twenty ordinary conditions passed both harm bounds and the strongest final gain was 68.68%. The frozen serial extension produced three fresh releases in frequency switching and missed the transfer gate. [Verified held-out results](WIDE_TRANSFER_LIVE_SERIAL_READOUT_TRANSFER_EXTERNAL_RESULTS.md) · [Protected-policy ledger](wide_transfer/protected-research-ledger.json)

A terminal payout defect invalidated the original gains in two variable-commitment families. A fresh corrected-payoff replication met the relative variable-count transfer gate in both. Three of ten ordinary conditions met the late 80% gain and 5% harm target, and neither nominated edit met the early target. The earlier flexure cohort replicates the delayed Duffing actuator. [Original results and erratum](WIDE_TRANSFER_VARIABLE_COMMITMENT_TRANSFER_EXTERNAL_RESULTS.md) · [Corrected-payoff results](WIDE_TRANSFER_VARIABLE_COMMITMENT_PAYOFF_CORRECTION_RESULTS.md)

In disclosed wave objective changes, rechecking a retained observation partition reduced map fitting from 72 to 16 resets. Using two authenticated monitoring pairs and twelve protected assignments shortened median map recertification further to 10,321 interactions and raised early gain to 47.50% on eight fresh draws. The new repair path stayed unused in the other three disclosed families. [Partition development](WIDE_TRANSFER_PERSISTENT_PROJECTION_DEVELOPMENT.md) · [Operating-evidence development](WIDE_TRANSFER_COMPACT_PROJECTION_DEVELOPMENT.md)

The previous opportunity check raised the native Ultimate Tic-Tac-Toe objective-edit gain from 29.17% to 53.27%. Its follow-up on disclosed storage and rank selection found that more frequent pressure tests shortened withdrawal and reduced ordinary cumulative gain. In a broader ledger comparison, 21 of 78 stationary joint 80% passes retained the joint target after all four edits. [Opportunity and memory panel](WIDE_TRANSFER_COHERENT_WINDOW_EXTERNAL_RESULTS.md) · [Pressure timing development](WIDE_TRANSFER_UNCOVERED_PRESSURE_DEVELOPMENT.md) · [Cross-law retention](WIDE_TRANSFER_CROSS_LAW_RETENTION.md)

The earlier variable-event route transferred to native Oh Hell, reaching 64.58% of oracle gain after the objective edit with a 1.92% conditional harm upper bound. The companion missed the late joint gain target. [Native companion](WIDE_TRANSFER_VARIABLE_HISTORY_NATIVE_COMPANION_RESULTS.md)

In the follow-up on disclosed tasks, randomized pulses plus a verified action-response check recovered 94.34% of oracle gain under altered radiative dynamics. The conditional harm upper bound was 3.45%. Six of nine ordinary conditions cleared joint 80% gain and 5% harm. Seven of nine registered gates passed. The follow-up starts in each target law with a fresh fit. [Verified development result](WIDE_TRANSFER_RANDOMIZED_MOTION_WITNESS_RESULTS.md)

In subsequent live service on disclosed tasks, both pulse arms held approximately 94% of oracle gain at the final clock in the radiative stationary, dynamics, objective and action laws. Objective and action changes required recertification, with median delays of 12,112 and 23,167 interactions. Gain after an observation recoding reached 14.11% of available improvement. Six of nine conditions met the joint late 80% gain and 5% harm target. [Live results](WIDE_TRANSFER_RANDOMIZED_MOTION_LIVE_RESULTS.md)

In a disclosed follow-up, delayed randomized action responses recovered 90.22% of oracle improvement after a shear dynamics change, with a 3.45% conditional harm upper bound. In live service, the learner reached the joint late 80% target in eight of twelve ordinary conditions. Reusing the archive after the shear objective edit raised early gain from 0.87% to 23.85%, below the 80% target. [Fixed-law results](WIDE_TRANSFER_DELAYED_MOTION_WITNESS_RESULTS.md) · [Live results](WIDE_TRANSFER_DELAYED_MOTION_LIVE_RESULTS.md)

In the disclosed latent transfer tasks, isolated probes separated overlapping replies. Rechecking reply structure after a live edit reached 93.85%–94.05% late gain, with early gain from 0.00%–23.36%. On native Banqi and network investment, fresh probes located the decision boundary in all 64 development draws. The fitted replay policies reached 27.90%–44.70% gain under the remaining exploration budget. [Live reply repair](WIDE_TRANSFER_SPACED_REPLY_LIVE_DEVELOPMENT.md) · [Preview replay and boundary checks](WIDE_TRANSFER_PREVIEW_REPLAY_DEVELOPMENT.md)

In subsequent disclosed tests, a checked public event located variable openings, and omitting repeated waits yielded 28.90%–45.27% gain under independent admission. In disclosed acoustic localization, accumulating stochastic reports reached 94.51% gain from a fresh fit in each ordinary law. An offline certificate limited the number of decisions changed by a policy, with separate bounds for unconditional and conditional harm. [Event-based discovery](WIDE_TRANSFER_EVENT_BOUNDARY_DEVELOPMENT.md) · [Asynchronous signal learning](WIDE_TRANSFER_ASYNCHRONOUS_SIGNAL_DEVELOPMENT.md) · [Bounded offline departures](OFFLINE_SPARSE_POLICY_DEPARTURES.md)

A registered live comparison on the disclosed acoustic task found that rechecking the sensor and rebinding the decision map shortened repair. Four of five ordinary laws met the late 80% gain and 5% harm target. Action remapping missed the late target, and all four changes missed the early target. [Live rebinding results](WIDE_TRANSFER_ASYNCHRONOUS_SIGNAL_REBINDING_RESULTS.md)

An offline sensitivity certificate bounds how much hidden selection a single history-triggered change can tolerate. In an exact matched-log comparison, identical observed policies and payoffs supported gains in one world and harmful substitution in another. The protected frontier contracts as the declared hidden-odds allowance grows. [Offline sensitivity analysis](OFFLINE_EVENT_ODDS_SENSITIVITY.md)

The metered repair lease improved recovery gain in saltwater intrusion and passed neither joint oracle target in any of its fifteen ordinary conditions. Initial-policy losses after the dynamics change exceeded the cumulative harm limit. No raw losses occurred during the subsequently retained aquifer requests. Vehicle crossing issued no initial certificates, and stochastic consensus produced no fitted repeated repair in changed dynamics. [Frozen learner and scoring](WIDE_TRANSFER_LEASE_RETENTION_FREEZE.md) · [Recovered held-out results](RESULTS.md#do-metered-repair-leases-transfer-to-a-new-policy-class-challenge)

The recurrent option qualification found high-gain controllers in native pipe flight and reactor recycle. Availability fell by the final clock, and all six adverse cumulative harm gates failed. None of the 15 ordinary conditions cleared the joint targets at both clocks. The independent replay verified all 35,328 outcomes. [Preselection freeze](WIDE_TRANSFER_RECURRENT_OPTION_FREEZE.md) · [Held-out results](RESULTS.md#do-learned-recurrent-options-transfer-and-stay-certified-through-recovery)

In the recurrent service qualification, capped pressure passed all six adverse cumulative harm gates and reduced adverse operational-loss cases from 694 to 94. It cleared neither joint gain target in any of 15 ordinary conditions. Public witnesses confirmed at least 84.95% of oracle gain at the capped operating shares. Independent reassembly verified all 35,328 hosted records. [Preselection freeze](WIDE_TRANSFER_RECURRENT_SERVICE_FREEZE.md) · [Held-out registration](WIDE_TRANSFER_RECURRENT_SERVICE_PANEL.md) · [Verified results](RESULTS.md#can-risk-capped-service-preserve-safety-and-improve-recovery-on-new-mechanisms)

In the recurrent screening qualification, the frozen survey arm reached joint 80% in 14 of 15 ordinary conditions and joint 90% in seven across native piston control, chromatographic separation, and intermittent checkpointing. All 15 ordinary safety gates, six adverse safety gates, and both refusal controls passed. The combined gate missed comparative lift across two families, preservation in two chromatography laws, and joint 80% after the chromatography objective edit. Independent replay verified all 70,656 cases. [Preselection freeze](WIDE_TRANSFER_RECURRENT_SCREEN_FREEZE.md) · [Held-out registration](WIDE_TRANSFER_RECURRENT_SCREEN_PANEL.md) · [Verified results](RESULTS.md#does-early-candidate-coverage-transfer-to-three-new-mechanisms)

External replication with the same learner reached joint 90% in all ten pursuit and compressor conditions. All 15 ordinary safety gates and both refusal controls passed. The three-family gate missed all five latent-skill gain conditions and showed a certified improvement over the pre-edit controller in one of three nominated edits. [Preselection freeze](WIDE_TRANSFER_RECURRENT_REPLICATION_FREEZE.md) · [Held-out results](RESULTS.md#does-the-unchanged-learner-replicate-near-oracle-recovery-and-adaptation)

The supported context learner improved every archive-restoration law at the two late checkpoints and passed its paired objective-adaptation test. The early objective recovery averaged 17.83% of ceiling gain. Pong and optical cavity control gained no lift from this mechanism, and the panel recorded zero joint 80% passes. [Preselection freeze](WIDE_TRANSFER_RECURRENT_CONTEXT_TRANSFER_FREEZE.md) · [Held-out results](RESULTS.md#does-supported-memory-transfer-through-early-recovery)

Reached-observation feedback cleared joint 90% in all five cable-tension laws at both late checkpoints. All 15 ordinary conditions passed safety. After changing cable dynamics, gain rose from 0.46% at the early checkpoint to 93.49% at cutoff. Native beacon tracking and latent laminate curing remained below 80% in all their laws. [Preselection freeze](WIDE_TRANSFER_RECURRENT_FEEDBACK_TRANSFER_FREEZE.md) · [Held-out results](RESULTS.md#does-reached-observation-feedback-transfer-to-independent-mechanisms)

The frozen public-evidence portfolio cleared joint 90% and safety in all five held-out dosing laws. Native color delivery remained below 52% in every law, and joint supplier offers remained below 47%. Fourteen ordinary conditions cleared the late harm gates, with no exposure to assess conditional harm after the native objective edit. [Held-out registration](WIDE_TRANSFER_COMBINED_EXTERNAL_PANEL.md) · [Verified results](RESULTS.md#observed-phase-transferred-to-held-out-dosing)

Reproduce the fifth panel's source checks and run one disjoint native smoke draw with the pinned dependencies.

```bash
python -m pip install -r wide_transfer/envelope-requirements.txt
python -m wide_transfer.verify_transport
python -m unittest discover -s wide_transfer/tests -q
MUJOCO_GL=disable python -m wide_transfer.transport_study smoke --family taxi --output results/transport-smoke
```

The fifth panel workflow scores all registered families and writes the verified CSV and each run's source manifest. [Fifth-panel workflow](https://github.com/phierhager/rl-generalization/actions/workflows/wide-transfer-transport-panel.yml)

The sixth panel evaluates improvement from certified incumbent trajectories with the learner and assessment sealed before task selection. Its native tasks test reset-level actuator uncertainty, language-conditioned goals, and an adversarial early-loss control. [Registered sixth panel](WIDE_TRANSFER_CONTINUAL_PANEL.md) · [Sixth-panel workflow](https://github.com/phierhager/rl-generalization/actions/workflows/wide-transfer-continual-panel.yml)

The seventh panel tests proposals learned from spatial contrasts on new native tasks. Its stationary comparator keeps incumbent learning active and uses raw observation IDs. The panel includes traffic dynamics in Freeway, two-joint control in Reacher Hard, and an irreversible-outcome control in Leduc Poker. [Registered seventh panel](WIDE_TRANSFER_STRUCTURED_PANEL.md) · [Seventh-panel report](https://github.com/phierhager/rl-generalization/actions/runs/47694226645/artifacts/16008692697)

The eighth panel adds protected repeated-action probes to the same decision and repair machinery. It tests a native symbolic puzzle, robotic puck manipulation, and an early-loss control, with matched stationary and post-inversion comparisons. [Registered eighth panel](WIDE_TRANSFER_REPEATED_PANEL.md) · [Eighth-panel workflow](https://github.com/phierhager/rl-generalization/actions/runs/47701350817)

The ninth panel tests independently checked categorical action effects on a new sliding puzzle and Minesweeper. Its MountainCar experiment measures within-family transfer under new edits because the simulator appeared in the first panel. A separate Swimmer6 companion evaluates the frozen ninth learner on new continuous dynamics. [Registered ninth panel](WIDE_TRANSFER_SPATIAL_PANEL.md) · [Family correction and companion](WIDE_TRANSFER_SPATIAL_COMPANION.md)

The tenth panel tests checked stochastic responses and fresh repair on procedural Maze and continuous Swimmer6, with a Snake collision control. Both the tenth learner and its ninth-learner comparator were sealed before selecting these tasks. [Registered tenth panel](WIDE_TRANSFER_STOCHASTIC_PANEL.md)

The eleventh learner stores checked categorical effects and uses them to infer hidden state after an observation change. Its release still requires an independent gain audit. The held-out panel tests Boxoban, Cheetah Run, and a Tetris refusal control. The TopSpin companion tests the archive on a new graph inside the representation's eligibility limits. [Learner and assessment freeze](WIDE_TRANSFER_ARCHIVE_FREEZE.md) · [Registered eleventh panel](WIDE_TRANSFER_ARCHIVE_PANEL.md) · [TopSpin companion](WIDE_TRANSFER_ARCHIVE_COMPANION.md)

The resource allocation experiment applies those two frozen learners to native job scheduling with irreversible commitments, stochastic delays, and a terminal payoff based on the whole schedule. Exact deterministic scheduling comparisons quantify attainable gain independently of the learner. [Resource allocation freeze](WIDE_TRANSFER_RESOURCE_FREEZE.md) · [Job Shop registry](WIDE_TRANSFER_RESOURCE_PANEL.md)

The replanning panel tests inverse effects and local replanning in CayleyPy Hungarian rings and continuous LunarLander. Its assessment uses paired gain margins against verified oracle upper bounds and retains the simultaneous 5% harm limits. It compares the new learner with the archive and separately measures the contribution of replanning under stochastic dynamics. [Replanning freeze](WIDE_TRANSFER_REPLANNING_FREEZE.md) · [New family registry](WIDE_TRANSFER_REPLANNING_PANEL.md)

The inventory companion applies the same frozen learners to OR-Gym lost-sales replenishment. Orders affect future inventory through two delivery delays, demand is stochastic, and the terminal payoff depends on cumulative profit. The evaluation uses an exact finite oracle under each regime. [Inventory freeze](WIDE_TRANSFER_INVENTORY_FREEZE.md) · [Inventory registry](WIDE_TRANSFER_INVENTORY_PANEL.md)

The live-response panel tests whether protected measurements reveal hidden changes in BinPack, Breakout, and Fish Swim while the current policy is active. The next frozen learner also builds feedback from its own rewarded trajectories, using public markers when independently supported. Its panel adds Space Invaders, Insert Peg, and two-agent Search and Rescue. A separately frozen successor tests whether finding valid action constraints transfers to Connector, BipedalWalker, and partially observed cooperative foraging. These panels charge resets and actions, use arbitrary-time changes, and report discovery, composition, certification, detection, repair, and recertification at the registered checkpoints. [Live-response registry](WIDE_TRANSFER_LIVE_RESPONSE_PANEL.md) · [Feedback registry](WIDE_TRANSFER_CERTIFIED_FEEDBACK_PANEL.md) · [Availability registry](WIDE_TRANSFER_AVAILABLE_FEEDBACK_PANEL.md)

The relative-feedback panel adds an incumbent-relative switch test and two recovery clocks. The structural portfolio freeze adds checked assignment search and earlier protected recertification. Its new panel tests geometric packing, hidden-state bidding, and continuous driving. [Relative-feedback registry](WIDE_TRANSFER_RELATIVE_FEEDBACK_PANEL.md) · [Structural portfolio freeze](WIDE_TRANSFER_STRUCTURAL_PORTFOLIO_FREEZE.md) · [Held-out task registry](WIDE_TRANSFER_STRUCTURAL_PORTFOLIO_PANEL.md)

The temporal portfolio adds action-conditioned observation histories inferred from existing exploration. It begins monitored release under a positive certificate while the response detector calibrates and can recheck recent evidence during structural repair. The held-out panel tests nonlinear tank regulation, Dots and Boxes, and simultaneous two-agent cleaning. [Temporal portfolio freeze](WIDE_TRANSFER_TEMPORAL_PORTFOLIO_FREEZE.md) · [Held-out registry](WIDE_TRANSFER_TEMPORAL_PORTFOLIO_PANEL.md)

The motion portfolio adds checked coverage plans learned from component movements and public layout evidence. Its repair checks which command meanings remain compatible with new observations and recertifies the resulting controller. The hosted freeze reproduced before selecting simultaneous warehouse delivery, Oshi Zumo, and nonlinear orbital rendezvous. [Motion portfolio freeze](WIDE_TRANSFER_MOTION_PORTFOLIO_FREEZE.md) · [Held-out registry](WIDE_TRANSFER_MOTION_PORTFOLIO_PANEL.md)

The completion portfolio adds a separately audited planning proposal for irreversible choices and their scoring prerequisites. It maintains beliefs over partially visible states, checks the observable consequences of its model, and can refit command meanings or response frequencies after a change. The held-out panel tests stochastic banking, competing graph construction, and hybrid microgrid dispatch. [Completion portfolio freeze](WIDE_TRANSFER_COMPLETION_PORTFOLIO_FREEZE.md) · [Held-out registry](WIDE_TRANSFER_COMPLETION_PORTFOLIO_PANEL.md)

The adaptive structure learner adds checked geometric writes, stochastic commitment planning, and inferred terminal-goal feedback. The hosted verification preceded selection of OpenSpiel Yacht, latent asset maintenance, and a flexible payload gantry. The held-out panel includes separate single-edit and repeated-edit assessments under the same frozen learner. [Adaptive structure freeze](WIDE_TRANSFER_ADAPTIVE_STRUCTURE_FREEZE.md) · [Held-out registry](WIDE_TRANSFER_ADAPTIVE_NOVEL_PANEL.md)

The evidence-frontier panel applies the previously frozen response-transport learner to three new tasks with latent state, stochastic or continuous dynamics, and delayed consequences. It measures gain and harm on two recovery clocks after arbitrary-time edits to goals, dynamics, observations, and command meanings. [Preselection freeze](WIDE_TRANSFER_EVIDENCE_FRONTIER_FREEZE.md) · [Held-out registry](WIDE_TRANSFER_EVIDENCE_FRONTIER_PANEL.md)

The checked-progress panel tests fresh evidence for reusing a previously learned goal after withdrawal. Othello, gyroscopic pointing and delayed allocation supplied strong feasible public witnesses. All 15 learner conditions missed the gain target at both clocks, and neither refusal control issued a task command. The stage comparisons trace reward discovery, goal validation, candidate quality and the time with a live release. [Preselection freeze](WIDE_TRANSFER_CHECKED_PROGRESS_FREEZE.md) · [Held-out results](RESULTS.md#complete-held-out-board-pointing-and-allocation-qualification)

Supplying a public candidate bank recovered the 80% gain and 5% harm targets in Othello and pointing across all five laws and both clocks. The control began after withdrawal and measured how well the existing machinery could select, certify and maintain a feasible controller. [Supplied-bank control](RESULTS.md#can-a-supplied-candidate-bank-sustain-certified-recovery)

Supplying successful public logs improved fitted feedback in Othello and allocation. Pointing still released no controller at either checkpoint, and no family met the logged-feedback study's registered target. [Logged-feedback control](RESULTS.md#can-successful-public-logs-supply-a-near-oracle-controller)

Allowing the learned controller to substitute actions in a quarter of the feasible reference's decision slots recovered near-oracle gain in all five pointing laws. The same schedule family fell short of the combined gain, safety, and action-change thresholds across a second domain. [Scheduled substitution results](RESULTS.md#how-many-learned-decisions-can-replace-a-feasible-reference)

Ranking single disagreements by estimated return differences fell short of the gain-lift gate against equal-rate random selection. A separate diagnostic measures the room for improvement under the payoff ceiling. [Targeted substitution results](RESULTS.md#can-return-evidence-identify-which-disagreements-to-accept)

The partial response panel tested an end-to-end learner on native Oware, stochastic bistable actuation and delayed qubit preparation. No condition cleared the joint gain and harm gate at both recovery clocks. Neither arm reached bounded response repair in its registered window. Stationary bistable actuation gave the strongest point gains, and both refusal controls passed. [Preselection freeze](WIDE_TRANSFER_PARTIAL_TRANSPORT_FREEZE.md) · [Held-out results](RESULTS.md#did-bounded-response-repair-transfer-with-learned-controllers)

The controlled withdrawal study compared whole returns with first-disagreement evidence on the same proposed policies in native Hearts, a stochastic excitable circuit and delayed batch inspection. Neither audit cleared the joint targets. The inspection observation edit produced a measurable point gain over the given reference, with too few deployments to establish the conditional harm bound. [Preselection freeze](WIDE_TRANSFER_TRIGGERED_AUDIT_FREEZE.md) · [Verified results](RESULTS.md#can-first-disagreement-evidence-certify-improvement-after-withdrawal)

The raw-harm screening study held the audit fixed and compared selectors with identical scouting evidence in native hyper-backgammon, traffic metering and sealed-bid procurement. Proposal selection differed on 202 draws. Every candidate audit fell short of the gain threshold. [Preselection freeze](WIDE_TRANSFER_HAZARD_SCREEN_FREEZE.md) · [Verified results](RESULTS.md#does-a-raw-harm-screen-choose-better-candidates-for-the-same-audit)

The observed-feedback panel learned one change from public observations in Clobber, thermal curing, and delayed quorum collection. At the final clock both arms passed the harm bounds in five conditions. The largest feedback gain over the given reference was 0.194 in remapped quorum collection. Neither arm cleared the joint near-oracle and harm targets at both clocks. [Preselection freeze](WIDE_TRANSFER_OBSERVED_DECISION_FREEZE.md) · [Verified results](RESULTS.md#can-one-observed-feedback-decision-improve-on-a-fixed-intervention)

The composition panel cleared the final 80% gain and harm gates in stationary and masked vacuum pumping. The same composition caused raw losses in a law whose repeated-boost failure was invisible in isolated training, and the independent audit rejected those proposals. The early checkpoint's conditional-safety power was bounded above by 0.020% under the original sample allocation. [Composition results](RESULTS.md#do-independently-learned-feedback-decisions-compose-safely) · [Checkpoint power](RESULTS.md#could-the-original-early-clock-establish-conditional-safety)

The stress-and-backoff panel met the registered early paired gain and safety criterion in two changed-dynamics families and recertified 332 simpler policies at the final clock. Masked optical alignment cleared the joint 80% target at both clocks. The qualification fell short of the across-condition target. [Frozen protocol](WIDE_TRANSFER_COMPOSITION_BACKOFF_FREEZE.md) · [Verified results](RESULTS.md#can-a-short-stress-test-repair-unsafe-compositions)

The blind monitoring study detected hidden failures faster with decision-specific probes in two held-out families. Operational raw losses fell from 408 draws to 11, while the two adverse laws missed the simultaneous operational harm bound. Two conditions cleared the joint 80% gate at both clocks. [Frozen protocol](WIDE_TRANSFER_MONITORED_COMPOSITION_FREEZE.md) · [Verified results](RESULTS.md#do-decision-specific-probes-detect-blind-changes-before-operational-harm)

Localized repair recertified two retained decisions after 248 matched raw alarms in finishing and renewable stock. The registered operational risk bounds passed in both adverse laws at 2.5% deployment assignment. Zero families cleared the paired gain threshold, and zero conditions cleared either joint oracle target at both clocks. [Frozen protocol](WIDE_TRANSFER_LOCALIZED_REPAIR_FREEZE.md) · [Verified results](RESULTS.md#does-localized-repair-preserve-useful-interventions-after-a-blind-withdrawal)

Pre-action readings improved the operational mixture under two families' edited objectives and commands. Informative readings reduced exposure to raw losses in separation and recall, while stale readings failed the 5% gate in both. Zero conditions passed either joint oracle target. [Frozen protocol](WIDE_TRANSFER_RESET_ROLE_FREEZE.md) · [Verified results](RESULTS.md#can-a-pre-action-reading-increase-safe-operational-use)

Comparative monitoring passed its component gate by detecting hidden objective reversals and reducing losses against the current reference in clamping and archival indexing. None of the ensuing single-policy repairs passed recertification. The joint oracle targets remain open. [Frozen protocol](WIDE_TRANSFER_RELATIVE_MONITOR_FREEZE.md) · [Verified results](RESULTS.md#can-current-reference-evidence-detect-a-hidden-reversal-of-gain)

Retesting retained interventions after an alarm independently recertified 380 repairs in photodetector exposure and residual search. The component gate passed in both families. Go's weaker reversal triggered no alarm, and the qualification still missed both joint oracle targets. [Frozen protocol](WIDE_TRANSFER_BANK_REPAIR_FREEZE.md) · [Verified results](RESULTS.md#can-current-protected-returns-recover-gain-from-retained-interventions)

Cumulative comparative evidence detected weak reversals in all three new families and passed the early repair gain gate in two. Native 2048 cleared both joint oracle targets for its available policy after the objective edit. Its gain offered at 2.5% operational assignment was +0.00633. [Frozen protocol](WIDE_TRANSFER_STREAM_BANK_FREEZE.md) · [Verified results](RESULTS.md#does-cumulative-evidence-detect-weak-reversals-early-enough-to-repair)

Repeated pre-command checks passed the high-use safety and gain comparison in native TwixT and the stochastic matching fund. Five of 15 ordinary conditions passed the 80% joint target at both clocks under 95% operational assignment. The web controller failed cumulative safety after rare losses from a recertified repair. All three stale-readout controls failed that safety gate. [Frozen protocol](WIDE_TRANSFER_GUARDED_FREEZE.md) · [Verified results](RESULTS.md#can-repeated-pre-command-checks-protect-high-use-policy-improvement)

Protected repair challenges passed the joint 80% gain and harm targets in all 15 ordinary conditions at both clocks and passed 90% in 12. The challenge reduced cumulative post-repair harm in all three families at 95% operational assignment. All three decoy challenges failed safety. [Frozen protocol](WIDE_TRANSFER_REPAIR_STRESS_FREEZE.md) · [Verified results](RESULTS.md#can-protected-challenge-screening-prevent-rare-losses-after-repair)

Independent positive-control confirmation withheld repair in all 4,608 inert-decoy draws and cleared all decoy and ordinary harm gates in three new task families. Fourteen of fifteen ordinary conditions met the joint 80% target at both clocks, and six met 90%. The estuary objective gain and two stationary alarm bounds missed their gates. [Frozen protocol](WIDE_TRANSFER_REPAIR_VALIDATION_FREEZE.md) · [Verified results](RESULTS.md#can-independent-confirmation-reject-an-inert-repair-challenge)

Calibrating the normal withdrawal rate from the protected audit cleared all three stationary false-alarm and timely-detection gates. Approved repairs survived the aligned and misdirected fault comparisons, including their separate forced-stratum replays. Nine of fifteen ordinary conditions cleared joint 80% and safety at both clocks. The largest measured remaining gap came from active guarded policy quality. [Frozen protocol](WIDE_TRANSFER_SCOPE_MONITOR_FREEZE.md) · [Verified results](RESULTS.md#does-the-protected-audit-calibrate-the-scope-monitor)

The conditional repair panel tested minority-history probes in Havannah, electrothermal switching and spectral sorting. Seven of fifteen ordinary conditions cleared joint 80% gain and safety at both clocks. Zero families achieved the preregistered gain lift. The stress screen rarely retained promoted context revisions, and all three misdirected challenges exceeded the harm limit after the learner confirmed a positive control. Forced-stratum replays identify the missed fault in each family. [Frozen protocol](WIDE_TRANSFER_CONDITIONAL_REPAIR_FREEZE.md) · [Verified results](RESULTS.md#do-protected-context-probes-improve-a-complete-repair)

The decision-matched challenge panel covered native Tiny Bridge, continuous gas absorption, and delayed stochastic grammar. Checking challenge evidence for the commands a candidate repeats brought all three misdirected controls below the 5% harm limit. Most revised decisions abstained. The resulting arm met the joint 80% gain and safety target in three of fifteen ordinary conditions at both clocks. [Frozen protocol](WIDE_TRANSFER_RELEVANT_CHALLENGE_FREEZE.md) · [Verified results](RESULTS.md#does-a-decision-matched-challenge-preserve-gain-while-preventing-harm)

The local recourse panel recovered 44.6% to 49.0% of oracle gain under misdirected challenges on native Lewis signaling, viscoelastic pressing, and reinforced urn sampling. It passed the recovery and remapping comparisons in all three families. Two ordinary conditions met the joint 80% gain and safety gates at both clocks. [Frozen protocol](WIDE_TRANSFER_LOCAL_REPEAT_FREEZE.md) · [Verified results](RESULTS.md#can-local-recourse-keep-useful-decisions-after-incomplete-challenge-evidence)

The substitute panel passed the action-remapping comparison on native Catch, continuous biomass competition, and stochastic streaming ranks. Final point gain rose from 55.0–68.1% to 75.9–81.9% of oracle improvement. Three of fifteen ordinary conditions met the joint 80% gain and safety target at both clocks, all stationary. [Frozen protocol](WIDE_TRANSFER_RECOURSE_SUBSTITUTE_FREEZE.md) · [Verified results](RESULTS.md#can-a-protected-substitute-improve-local-recourse)

The metered-repair panel recovered more gain after objective changes in native Deep Sea, continuous wave control, and stochastic latent order execution. Wave control and order execution passed the registered paired gain comparison at both clocks. The joint 80% gain and safety target passed in three stationary conditions. [Frozen protocol](WIDE_TRANSFER_REPAIR_ADMISSION_FREEZE.md) · [Verified results](RESULTS.md#can-metered-repair-recover-gain-after-late-alarms)

The event-timing panel improved early dynamics recovery in native Blotto, continuous granular flow, and stochastic rhythmic handoff. Final point gain reached 61.1–62.9% of oracle improvement, and all three paired lower bounds fell below the registered 0.06 final threshold. [Frozen protocol](WIDE_TRANSFER_EVENT_TIMED_FREEZE.md) · [Verified results](RESULTS.md#can-a-public-event-improve-the-timing-of-a-repaired-policy)

The shared-event panel credited 2.40–2.67 compatible paths per trial in native crowd modelling, continuous shear mixing and latent scene handoff. More banks included the fixed witness marker, and fewer fits executed its decision at least three times. The shared arm released fewer event policies and missed the dynamics gain gate in all three families. [Frozen protocol](WIDE_TRANSFER_SHARED_EVENT_FREEZE.md) · [Verified results](RESULTS.md#can-a-shared-trajectory-log-improve-timing-selection)

The trial-allocation panel increased matched intervention evidence at the same trial count. Native Dou Dizhu met the support criterion at both clocks, and stochastic spin feedback met it at the final clock. All three new families missed the paired gain thresholds while passing the dynamics harm gates. [Frozen protocol](WIDE_TRANSFER_EVENT_ALLOCATION_FREEZE.md) · [Verified results](RESULTS.md#can-trial-allocation-recover-useful-intervention-evidence)

Composed feedback improved final dynamics gain in Reconnaissance Blind Chess, continuous kite trim and stochastic bond percolation. Only chess passed the paired dynamics gain threshold at both clocks. Thirteen of fifteen ordinary conditions passed both harm gates. No condition passed the joint 80% gain and safety requirement at both clocks. [Frozen protocol](WIDE_TRANSFER_FEEDBACK_COMPOSITION_FREEZE.md) · [Verified results](RESULTS.md#can-two-checked-feedback-corrections-improve-recovery)

Checked cue roles improved dynamics recovery at both clocks in native Sheriff and continuous wetting and at the final clock in stochastic crystal growth. All three stationary conditions cleared the joint 80% gain and harm gates. The across-condition qualification remains open. [Frozen protocol](WIDE_TRANSFER_FEEDBACK_ROLE_FREEZE.md) · [Verified results](RESULTS.md#do-checked-cue-roles-transfer-across-arrival-times)

Earlier certification improved sampled dynamics recovery in all three held-out families. The common-rate monitor improved detection on the matched stale-readout comparison. Both early methods cleared both harm gates in all fifteen ordinary conditions at both clocks. Four conditions met the joint 80% requirement and the overall qualification remains open. [Frozen protocol](WIDE_TRANSFER_PROTECTED_PREFIX_FREEZE.md) · [Held-out results](RESULTS.md#does-earlier-certification-preserve-gain-and-detect-stale-observations)

The family history records prior native tasks and within-family replications so each new registration can be checked against earlier work. [Family history](WIDE_TRANSFER_FAMILY_HISTORY.md)

## Decision rule

The [research principle](PRINCIPLE.md) gives the baseline-relative certificate, the directional coverage argument, and the empirical test procedure.

Use the worst-case **gain over the reference policy** across a joint confidence set of models. The set should encode which consequences of a missing action can be inferred from related observations and how far that relationship may fail. At each displacement budget, choose the candidate with the highest lower bound on gain. Use the reference policy if that bound falls below the minimum gain. Joint model coverage gives the bound simultaneous validity even when the candidate was chosen by search.

The claim is about **directional coverage**. An action can have zero count while its model features are well constrained by other decisions. For example, in a correctly specified linear model with known features, uncertainty in an unseen query depends on how its feature vector projects onto directions measured in the log. Unmeasured directions need explicit bounds. In the pilot, source actions inform target actions through a stated bound on their difference in transition probabilities. Identical offline logs with opposite signs of improvement illustrate the cost of a wrong transfer assumption.

Plan deviations jointly when their consequences interact. The follow-up compares independent deviations with a policy that can deviate once per block. The two policies use the same evidence and confidence bound. By avoiding repeated deviations within a block, the second policy can take absent actions more often while maintaining a positive lower bound on return.

## What to measure

Track displacement, the estimated gain, and its lower bound together. The distance between the estimate and its bound measures how much plausible error could erase the gain. At fixed displacement, the maximum transfer error that still leaves a positive bound gives a sensitivity threshold with a direct performance interpretation.

One-step prediction errors matter in proportion to where a policy takes the model and how those errors change downstream value. With a common start distribution, the value error for a fixed policy is exactly

$$
J_M(\pi)-J_{\widehat M}(\pi)=\sum_{t=0}^{H-1}
  \mathbb E_{(s,a)\sim d^\pi_{\widehat M,t}}
   \left[(r_M-r_{\widehat M})(s,a)
    +(P_M-P_{\widehat M})V^\pi_{M,t+1}(s,a)\right].
$$

Here `d` is the state-action distribution at an individual step and `V` is the remaining value in the true MDP. The baseline-relative error is the difference of these corrections for the candidate and reference. This motivates measuring uncertainty along the decisions a policy changes, checking how it propagates over the plan, and evaluating maximization bias with matched candidates.

## Reproduce the pilot

Use Python 3.12. The experiment has no external package dependencies.

```bash
python -m unittest discover -s tests -v
python frontier.py --output-dir results
python block_frontier.py --output-dir results
```

The [GitHub Actions workflow](.github/workflows/frontier.yml) runs the tests and both registered seed sweeps. Download the `offline-rl-frontier` artifact from the [workflow runs](https://github.com/phierhager/rl-generalization/actions/workflows/frontier.yml) for the frontier tables, rate curves, fixed-policy errors, search-budget control, and run metadata.

## Confirmatory study

The confirmatory workflow tests branching, controlled continuous dynamics, and the Minari Inverted Pendulum benchmark. It evaluates model and search controls, compares calibration on held-out families and candidate generators, and tests whether spacing low-support actions expands the reliable frontier. [Registered protocol](CONFIRMATORY_PROTOCOL.md)

Run the smoke study with the core dependencies on Python 3.12.

```bash
python -m pip install -r confirmatory/requirements-core.txt
python -m unittest discover -s confirmatory/tests -v
python -m confirmatory --profile smoke --output-dir results/confirmatory-smoke
```

Dispatch the `full` profile in Actions for the registered run. The workflow evaluates development policies before fitting the risk predictors, freezes the held-out policies and predictions, then evaluates the frozen files in CPU shards. The `offline-rl-confirmatory-full` artifact includes the report, frontier curves, calibration bins, mechanism results, and row-level observations. The development and held-out artifacts contain the candidate hashes and frozen manifests. [Workflow runs](https://github.com/phierhager/rl-generalization/actions/workflows/frontier.yml)

To reproduce the full workflow on one machine, install the pinned benchmark dependencies and use a fresh output directory. The CLI downloads and verifies the public dataset on its first use.

```bash
python -m pip install -r confirmatory/requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m confirmatory --profile full --output-dir results/confirmatory-full
```

## Candidate-level error budgets

The paired error-budget study projects each model discrepancy through the candidate and reference occupancies and continuation values. It measures the error budget in units of nominal gain and tests whether that normalized score transfers across families and generators. The finite branching model set gives a bound conditional on model-set coverage. The continuous audit tests empirical calibration on frozen candidate policies. [Study protocol](CERTIFICATE_PROTOCOL.md)

Dispatch the `certificate` profile in Actions or run the same profile locally with the pinned confirmatory dependencies. The `offline-rl-certificate` artifact adds bound-coverage checks across horizons and search budgets. [Workflow runs](https://github.com/phierhager/rl-generalization/actions/workflows/frontier.yml)

## Planning with identified dynamics

The structural study maximizes displacement subject to a positive lower bound on gain. It estimates shared primitive success rates with time-uniform intervals and verifies the continuous planner in native coordinates with interval propagation. The `structure` profile evaluates both controlled families on fresh logs and reports paired lower bounds on the frontier extension. [Study protocol](IDENTIFIED_PROTOCOL.md)

## Signed audit correction

The `audit-center` profile tests whether propagating signed audit discrepancies through both policies improves error-budget calibration in the approximate families. It uses the same candidate rules and fresh controlled draws and reset seeds. [Replication protocol](AUDIT_CENTER_PROTOCOL.md)

The `native-center` profile adds an audit-validated native survival forecast to the same score. It checks whether retaining the termination coordinate improves calibration on the public corpus. [Native validation protocol](NATIVE_VALIDATION_PROTOCOL.md)

## What held-out success certifies

The coverage study asks whether passing held-out tasks says anything about tasks that demand more independent rules. It varies the number of rules while the horizon, decisions, noise and payoff stay fixed, and forecasts where standard memory agents fail before the held-out run. No confirmatory result exists yet. [Study protocol](COVERAGE_PROTOCOL.md) · [Commands](coverage_study/README.md)
