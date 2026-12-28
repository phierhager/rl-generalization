# Test only the action bindings that change the near-oracle decision

In the disclosed native Cribbage action edit, the public readback identifies the opening command and leaves six possible reply permutations. Give the analyst the exact old packet payoff table and the opening binding. Compare protected probes that discriminate between all possible reply bindings with probes that distinguish only sets of bindings that lack a common high-gain decision. The earlier readback analysis put the six-binding robust gain at 75.59% and supplied a six-reset sufficient assay for testing the oracle archive. [Readback limit](OFFLINE_CRIBBAGE_REPLY_IDENTIFICATION.md)

For a set of bindings $H$, solve for the largest expected gain a packetwise policy can guarantee over $H$. A target is attainable exactly when the retained set contains no inclusion-minimal subset whose common gain falls below that target. At 80%, every pair shares a sufficient policy, yet two triples each require further evidence. At 90%, the minimal failing sets are nine pairs. All 63 nonempty sets were checked against the optimizer's dual and the minimal-set characterization. [Payoffs and optimization](wide_transfer/terminal_binding_assay.py)

For a proposed packet-level action pair, sum the known grade-free payoff under each compatible binding. Individual grades are hidden and lie in $[0.985,1]$. The possible terminal total for binding $h$ is therefore $[0.985s_h,s_h]$ for its cumulative payoff $s_h$. Greedily choose the action pair that best separates the least separated required groups of intervals. An observed terminal total eliminates every incompatible interval. The archive control executes the best policy under the first compatible binding. The two-stage arm first separates bindings and then checks the implied archive on fresh protected resets. [Probe rules](wide_transfer/terminal_binding_assay.py)

## Results on fresh disclosed draws

Use 512 matched histories per fixed binding and stress law, generated from seed `2341912`. The four-lot probes intervene only in the first four of twelve lots and settle at the same terminal clock as full probes. Each reset charges 134 interactions. Counts below sum the six fixed binding cases on their common 512 streams.

| First protected reset | Active lots | Unique binding | Compatible gain at least 80% | Compatible gain at least 90% |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 4 | 2,244 / 3,072 | 3,069 / 3,072 | 2,732 / 3,072 |
| Archive | 4 | 2,317 / 3,072 | 3,072 / 3,072 | 2,778 / 3,072 |
| Separate all bindings | 4 | 2,924 / 3,072 | 3,070 / 3,072 | 2,994 / 3,072 |
| Separate 80% conflicts | 4 | 1,484 / 3,072 | 3,072 / 3,072 | 2,558 / 3,072 |
| Separate 90% conflicts | 4 | 2,578 / 3,072 | 3,072 / 3,072 | 3,071 / 3,072 |
| Separate all bindings | 12 | 3,072 / 3,072 | 3,072 / 3,072 | 3,072 / 3,072 |

Separate the diagnostic question from the check of the deployed decision. With a reply law independently changing by lot, full probes that separated all bindings admitted 49 of 512 first-reset claims of 90% gain whose implied policies fell short of 90% of that mixture's own oracle. After a halfway edit the corresponding count was 102 of 512. Following the diagnostic with a full fresh archive check reduced these counts to zero. It ruled out all fixed bindings in 509 and 512 stress histories respectively. Starting with the archive also yielded zero subthreshold claims after two full resets. Probing only the first four lots retained the old binding in every halfway-edit history even after six resets. The resulting 100% gain claim corresponded to **88.55%** under the true full-horizon edit.

When the active reply binding instead redraws independently once per reset, a whole protected transcript agrees with one fixed law. Even a perfectly discriminating probe sees only one law across $k$ resets with probability $2^{1-k}$ for an equal two-law mixture. Any interval test that keeps every legitimately fixed law must accept those histories. The two-stage full probe rejected every fixed binding on 265 of 512 mixture histories after two resets and 494 of 512 after six. This identifies a cost of checking persistence across independent resets even when the within-reset decoder is exact. All 648 result rows reproduced byte for byte with SHA-256 `c6151ec89e5f6e65c248f093a0eb286ca379dfb84e20e9ef119f88fbd676ad1f`. The comparison grants the old payoff and action coordinates. It measures conditional gain and falsification of fixed binding laws in the disclosed mechanism. Operating harm is measured separately in the live study. [Matched results](wide_transfer/terminal-binding-assay-engineering.csv) · [Live archive and readback results](WIDE_TRANSFER_LIVE_COMPLETE_PROGRAM_ARCHIVE_RESULTS.md)
