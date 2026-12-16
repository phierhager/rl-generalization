# Locate the decision that triggered a delayed operating loss

The adaptive evidence transfer experiment recorded seven adverse operating arm losses across three matched histories. Replay those signed histories with instrumentation that records when the underlying simulator first schedules the delayed fault. Then replay the same inputs and suppress only that hidden effect in the affected operating episode through the original alarm clock. Measure whether the public observations, commands and payable returns agree up to that clock. This forensic replay uses private simulator state after the reported experiment. [Original incidents](wide_transfer/adaptive-evidence-transfer-external-incidents.csv) · [Replay implementation](wide_transfer/first_harm_commitment_replay.py)

| Family and draw | Affected arms | Fault trigger after edit | First differing public outcome after trigger | Protected checks between edit and the recorded loss |
| --- | ---: | ---: | ---: | ---: |
| Queue migration 2282063 | 3 | 8 interactions | 7 interactions | 0 |
| Inventory hedge 2282079 | 1 | 524 interactions | 7 interactions | 0 |
| Inventory hedge 2282710 | 3 | 3,368 interactions | 7 interactions | 1 combined-mode check |

All three complete signed histories reproduced exactly. The replay that suppressed each fault matched the original public trajectory through the step before the loss. In the queue history the fault-triggering command pair occurred within an episode already running when the edit arrived. In each inventory history the episode began after the edit. All seven original raw outcomes were zero, with payment held at the corresponding reference floor. Those pairs are causal triggers in the evaluated simulated laws. Useful evidence before the trigger could come from an independently validated restriction on the action pair or a protected intervention that exposes its hidden pressure condition. [Signed timing records](wide_transfer/first-harm-commitment-replay.csv)

The seven timing rows reproduced byte for byte with SHA-256 `63b78be35082b5ead7ea2d68a81114a3541b5abf60e61154d1ea879e892a0e38`.

## New families in the joint-credit transfer

The same replay procedure located each triggering command in the ten signed operating-loss histories from the joint-credit transfer. The 22 aliased arm losses appeared five interactions after their first trigger. The six misdirected arm losses appeared seven interactions after it. Each paired suppression run preserved the public trajectory until the original loss. The earliest new trigger came 17 interactions after the hidden edit in restless redundancy, inside an episode that had already begun. The two aliased resonance histories triggered after 688 and 857 interactions and before the first completed post-edit pressure check. [Verified held-out results](WIDE_TRANSFER_PAIR_CREDIT_TRANSFER_EXTERNAL_RESULTS.md) · [Trigger timing](wide_transfer/pair-credit-transfer-external-harm-commitment.csv)

All 28 new arm records reproduced byte for byte with SHA-256 `15a19c8a4440474ea066c374bdbc178b1b4f663d20917473debd493786cecf43`. The original seven-record replay still matches its published digest.
