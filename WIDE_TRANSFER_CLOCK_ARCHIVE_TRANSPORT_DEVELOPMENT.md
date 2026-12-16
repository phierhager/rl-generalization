# Transporting clock-conditioned policies across observation changes

A candidate can survive a change in observation labels if the action-conditioned transition graph remains recognizable and the mapped policy still earns a protected return. On three previously disclosed families, this approach recovered some early gain after an edit. The effect on final and cumulative gain varied, with failed map searches drawing interactions from fresh fitting.

## Matched development experiment

Freeze the live clock controller and the spread pressure schedule for both arms. The transport arm attempts to align the archived and current strongly connected components by preserving every modal successor under each permitted command. It uses 16 protected pulses to fit the model, six to select the delay and six to check it. It proceeds with at most eight compatible mappings. When several mappings survive, it compares their protected returns in a separate crossover. An independent return screen determines whether to nominate the mapped controller. The ordinary downstream certificate still decides deployment. Charge all attempted transport interactions against the same deadline as the fresh fit. Compare both arms over 16 matched draws per family and law, 2272500–2272515, for 336 histories and 672 arm records. [Implementation](wide_transfer/clock_archive_transport_development.py)

## Results

The table reports mean certified gain as a percentage of oracle improvement. Arrows indicate fresh fitting followed by attempted transport. A compatible draw has at least one complete mapping and a nomination has passed the independent return screen.

| Family and edit | Compatible draws / nominations | Early gain | Final gain | Cumulative gain |
| --- | --- | --- | --- | --- |
| Fluidic jet observation | 9 / 9 | 0.00 → 15.01 | 63.15 → 55.12 | 29.19 → 26.94 |
| Streaming syndrome observation | 9 / 7 | 0.00 → 0.00 | 27.55 → 31.03 | 11.88 → 13.97 |
| Delayed latch observation | 0 / 0 | 0.00 → 0.00 | 82.65 → 77.45 | 38.97 → 30.38 |
| Fluidic jet objective | 8 / 8 | 17.72 → 25.21 | 41.86 → 43.69 | 29.25 → 32.48 |
| Streaming syndrome objective | 6 / 6 | 5.90 → 8.00 | 18.64 → 20.92 | 11.35 → 14.12 |
| Delayed latch objective | 5 / 5 | 0.00 → 15.17 | 78.38 → 76.27 | 37.59 → 36.55 |
| Delayed latch actions | 5 / 5 | 0.00 → 15.17 | 77.24 → 77.15 | 37.34 → 37.21 |

Every observation draw attempted transport. The mean attempt cost per draw was 2,585 interactions for the jet, 2,602 for syndrome alignment and 1,848 for the latch. Both arms saw a raw operating loss on the same misdirected syndrome draw. There were zero paid losses and zero scope failures. The sample counts support a development diagnostic. The registered external safety test uses separately specified simultaneous harm bounds.

An independent replay reproduced the complete CSV byte for byte, with SHA-256 `15b0c114732395715a2844923ed438a0d12b584d4145e8375afead83f692610a`.

Preserving the command-labeled graph supported some useful nominations and still gave a poorer cumulative result for two of three observation edits. Any next comparison should test whether evidence collected during the ordinary audit can screen for compatible mappings before it spends a separate alignment budget. It should preserve a matched fresh-fit control, include failed searches in the cost, and use fresh draws.
