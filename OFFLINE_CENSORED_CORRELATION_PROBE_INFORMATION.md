# Observation timing determines which transition law can be identified

In censored serial-correlation diagnosis, the latent mode determines whether a hidden sign usually persists or alternates. A single observed sign is uniformly distributed under both modes. A sequence of signs received only at even lags is also distributed identically under both modes. Every decision rule using such a transcript has 50% mode accuracy under equal prior probabilities, regardless of the number of probes. [Registered task](WIDE_TRANSFER_LIVE_INVENTORY_SCOPE_TRANSFER_EXTERNAL.md) · [Transition implementation](wide_transfer/live_inventory_scope_transfer_external_tasks.py)

Let the transition flip probability around the mode's intended sign be \(\epsilon\), and let successive received signs be separated by \(d\) interactions. Their probability of agreement under the persistent mode is \((1+(1-2\epsilon)^d)/2\). For the alternating mode, the same expression uses \((-1)^d(1-2\epsilon)^d\). A missed report can turn a proposed informative comparison into an even gap. After a sign is received, a schedule that waits for the next odd lag makes each subsequent received comparison informative. The schedule uses the time of the last received report and the public batch start. [Exact calculation](wide_transfer/censored_correlation_probe_information.py)

| Disclosed channel and probe cap | Consecutive probes | Wait for odd lag after last received sign | Even-spaced probes |
| --- | ---: | ---: | ---: |
| Registered channel, three probes | 92.97% | 95.98% | 50.00% |
| Registered channel, five probes | 98.81% | 99.52% | 50.00% |
| Additional transition and censoring noise, five probes | 89.57% | 91.71% | 50.00% |
| Frequent censoring, eight probes | 94.24% | 97.02% | 50.00% |
| Additional transition and censoring noise, twelve probes | 98.82% | 98.52% | 50.00% |

Compute exact likelihoods for the two modes conditional on each received-gap sequence and integrate over independent censoring and the five equally likely deadlines. The extra-noise cases use transition flip and censor probabilities of 11% and 23%, or 2.7% and 45%. Under the registered channel, at three probes the adaptive schedule reduced the probability of receiving zero informative pairs from 9.16% to 2.04%. At twelve probes in the noisier setting, waiting for eligible gaps meant attempting only 11.25 probes on average. The consecutive schedule then achieved the higher accuracy. All 72 rows reproduced byte for byte. [Calculated outcomes](wide_transfer/censored-correlation-probe-information.csv)

The Bayes decoder in this calculation knows the two possible transition laws and their noise rates. The result isolates the cost of collecting the right evidence with that decoder. In the live comparison, the learner must discover which observable comparisons are useful and which terminal commands they support. Mode accuracy here measures neither the online learner's gain nor its operating harm. [Frozen live learner](WIDE_TRANSFER_LIVE_INVENTORY_SCOPE_FREEZE.md)
