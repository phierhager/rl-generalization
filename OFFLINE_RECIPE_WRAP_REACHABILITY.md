# Reachable readings limit what directed probes can identify

The filter and counterweight observation edits are now disclosed. Their signed scout replay found a wrap in every sampled filter history and none in the sampled counterweight histories. Replay of all four successful counterweight repairs found a wrap in each. This calculation asks how much a more informative command sequence could change that evidence rate before adding a sensor or changing the reset distribution. It grants the known additive effects, sensor modulus and public group opening to the informed probe. [Held-out evidence](WIDE_TRANSFER_LIVE_ADDITIVE_RECIPE_EXTERNAL_RESULTS.md) · [Exact calculation](wide_transfer/offline_recipe_wrap_reachability.py)

For a group with opening reading $w$ and $k$ remaining observed transitions, a wrap requires $w+k d_{\max}\ge M$. If the opening distribution places mass $p$ on those readings and each reset has $s$ independent groups, the probability of a witness after $n$ resets is at most $1-(1-p)^{sn}$. The exact informed probe reaches this bound in both tasks at four resets. The witness additionally requires observing the same command without a wrap. [Reproduced probabilities](wide_transfer/offline-recipe-wrap-reachability.csv)

| Recode and readout | Independent witness probability | Repeated-command witness probability | Informed upper bound | Minimum resets for 80% / 90% witness probability |
| --- | ---: | ---: | ---: | ---: |
| Filter, existing | 99.23% | 98.48% | 99.999% | 1 / 1 |
| Counterweight, existing | 0.48% | 2.04% | 7.92% | 79 / 112 |
| Counterweight, one additional terminal reading | 1.77% | 4.04% | 7.92% | 79 / 112 |

The counterweight ceiling comes from one reachable opening in 243 equally weighted recipe draws. Observing one more transition improves random evidence collection and leaves the reachable opening mass unchanged. At the existing scout budget, a useful counterweight repair needs another source of evidence. Possible sources include a verified correspondence to an earlier sensor or protected resets that reach more informative openings. The bound concerns same-command wrap evidence within the specified reset and action interface. [Earlier observation binding comparison](WIDE_TRANSFER_LIVE_OBSERVATION_BINDING_RESULTS.md)
