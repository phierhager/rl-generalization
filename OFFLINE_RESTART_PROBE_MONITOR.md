# Keep protected checks sensitive after long periods of agreement

Accumulate evidence from many clean protected checks and a late change can take many new checks to reverse it. Keep a preassigned share of the evidence budget for each potential onset. Let $e_t$ be a nonnegative factor with conditional expectation at most one under the incumbent's protected outcome law. The bounded report-noise check supplies such factors for terminal payouts after conditioning on the pre-payoff trace. [Outcome evidence and its assumptions](OFFLINE_NOISY_PROBE_EVIDENCE.md)

Start a product of these factors at every protected query $s$ and give it initial weight $w_s=1/(s(s+1))$. The weighted evidence at query $t$ is

$$
E_t = \frac{1}{t+1} + \sum_{s=1}^{t} w_s\prod_{j=s}^{t}e_j.
$$

The first term holds the weights of future starts. Since each weight enters at its assigned query, $E_t$ is a nonnegative supermartingale with $E_0=1$ under the stable checked law. An alarm at $E_t\ge1/\alpha$ has probability at most $\alpha$ over all protected query times under that law. One running sum suffices to update it. A change at query $s$ can trigger the alarm when its post-change product exceeds $1/(\alpha w_s)$, regardless of the evidence accumulated before query $s$. The guarantee uses valid conditional factors and a single monitored spell. A service that opens multiple spells can allocate a false-alarm budget across them.

In the disclosed latch fixture, use a known incumbent and repeat its complete protected program with independent noisy parity reports. Use 12 stable histories and their matched histories with a persistent change in the update law starting at queries 37 through 65. Apply a 5% alarm threshold and the same factors to the weighted procedure and a product beginning at the first query. The weighted procedure alarmed on the second post-change query in ten histories and the third in two. The first-query product alarmed on none within 25 post-change queries. Both procedures produced zero alarms on the 12 stable traces. The comparison assumes protected reset outcomes with good power against the changed update law and measures detection in complete protected queries. Its costs include each query and the time until it is available. Operating harm and readmission under within-episode changes require separate evidence. [Streaming monitor](wide_transfer/offline_restart_probe_monitor.py) · [Matched engineering checks](wide_transfer/tests/test_offline_restart_probe_monitor.py)
