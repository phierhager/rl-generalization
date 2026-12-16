# What can spacing change at a fixed probe budget?

Suppose a persistent edit occurs at a uniform phase of a periodic protected-test schedule. Test identity and its potential outcome remain fixed when the scheduled time changes. Compare two probes run at the same point every $L$ interactions with those same two probes spaced $L/2$ apart. Let $A$ and $B$ indicate whether each corresponding test would detect the edit. Their joint law is independent of edit phase and applies to either order of the two consecutive tests. For a detection deadline $T$ between zero and $L$, the spread schedule improves detection probability by

$$
\frac{\min(T,L-T)}{L}\Pr(A\cap B).
$$

At $T\le L/2$, pairing offers both probes with probability $T/L$. Spreading offers either individual probe with probability $T/L$ each. The difference is the overlap between their detection events times $T/L$. At $T\ge L/2$, spreading offers both with probability $2T/L-1$ and each individual probe with probability $1-T/L$. Subtracting the paired probability gives the same overlap times $1-T/L$. The overlap remains the relevant quantity with dependent test outcomes. A fault detectable by exactly one of the two tests gains no detection probability from spacing in this calculation. [Independent phase enumeration](wide_transfer/pressure_spacing_bound.py)

| Protected detection evidence | Paired detection by 4,096 | Spread detection by 4,096 | Gain |
| --- | ---: | ---: | ---: |
| Two independent probes, each detects 75% | 62.50% | 81.25% | 18.75 points |
| Independent probes detect 80% and 40% | 58.67% | 69.33% | 10.67 points |
| One probe detects 80% and the other is blind | 53.33% | 53.33% | 0.00 points |
| Each probe detects half of faults with disjoint detection events | 66.67% | 66.67% | 0.00 points |

The table uses $L=6{,}144$. More generally, for identical independent probes with detection probability $d$, the chance of detection in a window containing $n$ probes is $1-(1-d)^n$. At a uniform edit phase, the expected probe count in a fixed window depends only on the rate. Equal spacing makes the count take the two integers around that mean. Since the detection function has decreasing discrete increments, that count distribution maximizes expected detection among schedules of the same rate.

The calculation concerns detection by a time limit under stable probe outcomes. In service, changing the timing can change the encountered history, which probe modes remain useful, and the chance of an operating loss before detection. Matching probe identity controls one part of that comparison. Log the costs and operating outcomes separately when testing the principle. [Matched-probe evidence](WIDE_TRANSFER_MATCHED_PRESSURE_PROBES_DEVELOPMENT.md)
