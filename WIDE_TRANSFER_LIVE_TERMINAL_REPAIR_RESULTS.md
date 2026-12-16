# Reusing checked transitions accelerated recovery after a hidden goal change

All 94 jobs passed. Independent verification matched 92 signed source archives covering 11,776 paired draws, all 23 engineering histories, 46 scientific replays, and the three hosted report files. The report SHA-256 is `7760f54b3ac7440f9cce25ae61770e6672e64fe4487f36b6ec702d2342d64650`. All eight registered development gates passed. [Registration](WIDE_TRANSFER_LIVE_TERMINAL_REPAIR.md) · [Hosted report](https://github.com/phierhager/rl-generalization/actions/runs/49202053952/artifacts/16712862840) · [Signed sources](wide_transfer/live-terminal-repair-signed-sources.csv) · [Independent replays](wide_transfer/live-terminal-repair-independent-replays.csv)

| Reserve law | Early gain, cold → reuse | Final gain, cold → reuse | Fresh certificates, cold → reuse | Reused model certificates |
| --- | ---: | ---: | ---: | ---: |
| Stationary | 92.36% → 92.36% | 92.36% → 92.36% | 0 → 0 | 0 / 512 |
| Dynamics | 71.59% → 71.59% | 71.59% → 71.59% | 0 → 0 | 0 / 512 |
| Objective | 0.18% → 29.83% | 89.89% → 90.42% | 499 → 500 | 463 / 512 |
| Observation | 0% → 0% | 0% → 0% | 0 → 0 | 0 / 512 |
| Command exchange | 0% → 0% | 89.51% → 90.07% | 497 → 500 | 0 / 512 |

After objective reversal, mean clipped time to a fresh certificate fell from 18,715 to 14,179 interactions. The simultaneous paired lower savings were 3,645 interactions, and the simultaneous early gain lift was at least 22.27 oracle points. The reuse arm cleared both late joint 80% gates, with simultaneous gain lower bounds of 86.04% and conditional and unconditional harm upper bounds of 1.92%. The early gain of 29.83% shows how much of the initial recovery window remained unavailable even after reusing transitions. [Verified cells](wide_transfer/live-terminal-repair-cells.csv)

Among the 500 successful objective repairs, a mean of 4,007 interactions elapsed before refitting began, 3,424 went to fitting and outcome search, and 6,301 went to the fresh audit. Only 165 of 512 draws had recertified at the sampled early clock, and the other draws earned zero early gain. Giving every recertified controller full oracle gain at the 95% operating share would have raised the measured early gain to at most 30.62%. [Verified source receipts](wide_transfer/live-terminal-repair-source-receipts.csv)

The checks rejected all 504 admitted archives after command exchange and all 504 after observation recoding. Cold fitting recovered command-exchange performance at the late clocks. Both arms stayed at retreat after observation recoding. After the dynamics change, the retained reserve controller kept earning 71.59% of oracle gain and the payoff monitor raised no repair alarm on the admitted archive draws. [Repair procedure](wide_transfer/live_terminal_repair.py) · [Verified cells](wide_transfer/live-terminal-repair-cells.csv)

The shared parity fallback issued zero releases. Switchboard final gains peaked at 27.71% across ordinary laws, with identical arms. In its misdirected law, one of 298 operationally exposed draws incurred a raw loss. The verified payout floor held, and the simultaneous conditional and unconditional harm upper bounds were 4.12% and 2.42%. No other live operational losses or paid losses occurred in the reuse arm. Both adverse reserve laws offered 71.59% gain and recorded zero operational raw losses. The adverse fault began at the hidden edit in this comparison. [Registered decision](wide_transfer/live-terminal-repair-verdict.json) · [Source receipts](wide_transfer/live-terminal-repair-source-receipts.csv)

This verifies reuse under a disclosed change that invalidates the objective while preserving the tested transition directions. A new frozen portfolio will test discovery, certification and repair on independent families. [Prospective learner seal](WIDE_TRANSFER_TERMINAL_STRUCTURE_FREEZE.md)
