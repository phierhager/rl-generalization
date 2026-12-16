# External test of the combined public-evidence portfolio

The hosted learner seal matched all seven local replay hashes before task selection on December 12, 2026. This registration adds the task adapters and eligibility evidence. The four arms, interaction budgets, protected pressure checks, scoring, and draw roster come from the preselection protocol. [Hosted learner seal](https://github.com/phierhager/rl-generalization/actions/runs/49034349805/artifacts/16641834618) · [Frozen protocol](WIDE_TRANSFER_COMBINED_EXTERNAL_FREEZE.md)

| Family | Process and public readings | Dynamics edit | Objective edit | Observation edit | Action edit |
| --- | --- | --- | --- | --- | --- |
| Native MPE2 Collect Treasure | A native collector carries a randomly colored item into the matching receiver's contact region. MPE2 updates movement, pickup, and delivery. The adapter repeats four independent dispatches with fixed receivers and visible cargo, position, velocity, and delivery state. Native delivery settles at the dispatch horizon. | Increase native motion damping. | Credit a matching delivery after the collector returns to the dispatch line by the deadline. | Reflect position and velocity and exchange the visible color labels. | Swap the two direction commands. |
| Peristaltic dosing | A rotating roller displaces liquid through a compliant tube into two collection chambers. The selected valve takes effect one step later. Stochastic compliance drives available volume, and opening a valve while flow is inactive adds stress. The controller sees rotor position and a pressure bin. | Change the phase of flow relative to rotor position and reduce compliance. | Credit the other chamber assignment for each stroke. | Shift the rotor encoding and coarsen the compliance reading. | Swap the two valves. |
| Joint supplier offers | Requests change two hidden terms and yield separately delayed quotes. The controller commits after both quotes have faded. A request can depend on either quote or the pair, and each commitment changes the next suppliers' latent stance. Four lots settle at the terminal clock. | Delay the second supplier's report by a step and reverse its polarity. | Credit the opposite compatible slot. | Relabel both quote alphabets. | Swap the two commitment commands. |

Collect Treasure uses the MPE2 physics substrate from earlier particle tasks and adds color-dependent pickup and delivery. The dosing process uses directed displacement, a delayed valve, and irreversible collection. The supplier process has two distinct acquisition actions in context, two separate delayed quotes, and later decisions that can depend on either or both observations. The legacy renewed-key task exposed its keys passively, and the previous destructive assay provided one acquired reading per lot. [Native family history](WIDE_TRANSFER_FAMILY_HISTORY.md) · [MPE2 source](https://github.com/Farama-Foundation/MPE2) · [Task source](wide_transfer/combined_external_tasks.py)

Edits can occur at any charged interaction, including mid-dispatch or while a quote is pending. Categorical readings encode public sensor data only. Each task produces a terminal payout with a fixed retreat. Missing a delivery, misrouting liquid, or choosing an incompatible contract consumes gain. Authentic protected resets apply the registered retreat floor to raw losses. The two refusal comparisons use the supplier task with absent and falsely advertised protection. [Registration adapter](wide_transfer/combined_external_panel.py)

## Independent eligibility

- Replay 64 separate eligibility seeds in each pressure stratum and ordinary law. The fixed witnesses use only public readings and their known law. Require at least 90% of the available gain and at least 83% after the registered operating share. Require at least 16 productive native movement steps on average for the native witness. At each nominated edit, the stationary witness must earn at most 70% of available gain.
- Replay 16 matched fault sequences in each family. Their public traces must agree up to the first affected decision; the two delayed raw failures must occur at distinct times and pay the protected retreat. Check rejection of a misdelivered pressure ticket and the frozen lifetime harm allocation.
- Verify that the same fixed actions produce identical public trajectories under each original and edited objective. For the joint offer task, verify all four retained quote combinations at a joint request with identical last six public readings. Flipping either quote changes the useful action, and omitting either request reduces the fixed witness's gain on the joint contract fixture.

The nominated recoveries are action remapping in native delivery, dynamics in peristaltic dosing, and objective in joint supplier offers. The original supplier timing edit moved both reports and caused the first to overlap a later request. Eligibility work fixed the first report's window and kept the delay on the second. The learner and scoring were already sealed. Eligibility seeds are distinct from the locked engineering identity and qualification cohort.

| Family | Worst ordinary witness gain | Worst gain after planned operating share | Stationary witness after nominated edit |
| --- | ---: | ---: | ---: |
| Native color delivery | 100.00% | 89.42% | 0.00% |
| Peristaltic dosing | 98.55% | 87.01% | 39.10% |
| Joint supplier offers | 96.19% | 85.13% | 0.00% |

All three families passed the paired fault and lifetime allocation checks. These percentages describe the fixed eligibility witnesses. [Eligibility evidence](wide_transfer/combined-external-headroom.csv) · [Qualification workflow](.github/workflows/wide-transfer-combined-external-panel.yml)
