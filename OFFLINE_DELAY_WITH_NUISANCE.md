# Isolate an action's immediate effect from its delayed effects

Strict alternating commands resolve a known actuator's delay in the earlier two-law calculation. The same commands provide zero information about the immediate effect when the delayed coefficients are free. With binary alternating commands, the current command is a multiple of the preceding one. Both fit the same observed response. This failure occurs despite equal marginal use of both commands. [Known-parameter comparison](OFFLINE_DELAY_EXCITATION.md)

Let \(Z\) contain an intercept, the preceding \(k\) commands and an optional linear time trend. Let \(u\) be the publicly recorded current command. Consider Gaussian response innovations with known noise scale \(\sigma\) and mean

\[
\mathbb E[Y] = \alpha u+Z\gamma.
\]

The objective-relevant distinction is \(\alpha=0\) versus \(\alpha=\beta>0\). Earlier effects \(\gamma\) are arbitrary in both laws. Write \(Q\) for projection onto the orthogonal complement of the nuisance columns. The two laws can agree exactly along the nuisance columns. Their remaining standardized separation is

\[
D=\frac{\beta}{\sigma}\sqrt{u^\top Q u}.
\]

The coefficient of \(Qu\) in the projected observation has the same law for every nuisance value, so a one-sided Gaussian test attains the most powerful threshold against the closest pair of laws. The information \(u^\top Q u\) is zero when the immediate action lies entirely in the nuisance span. Action histories arranged to visit each of the \(2^{k+1}\) binary combinations once have orthogonal current and preceding actions over a complete cycle. They attain the ceiling of \(H\) units of information at \(H\) steps when the only additional nuisance is an intercept. Include the preceding \(k\) commands at the start of each log.

An unknown drift can correlate with the order of that same cycle. Choosing the starting phase by maximizing the residual information uses only the planned commands and time index. The experiment compares this phase with a fixed phase and with 1,024 independently randomized command sequences of the same length. With four possible delayed coefficients and 32 steps, the following are the normalized favorable gain ceilings at a 5% adverse release rate.

| Action schedule | Unknown lag coefficients | Unknown lag coefficients and drift |
| --- | ---: | ---: |
| Hold a constant command | 4.75% | 4.75% |
| Alternate every step | 4.75% | 4.75% |
| Independent randomized commands, mean | 85.94% | 84.63% |
| Visit every action history, fixed phase | 89.66% | 76.81% |
| Visit every action history, balanced phase | 89.66% | 89.66% |

An independent exact rational projection reproduced the residual information in all 72 deterministic cells and agreed with the balanced phase optimum. The remaining 18 cells use matched sets of randomized commands across the two nuisance specifications. These gain limits allow a 5% adverse release probability. They retain the assumed linear innovation model and known noise law, and the resulting conditional harm among releases in the deliberately harmful law is 100%. The direction for an experiment is the part of an action's effect that remains distinguishable after accommodating other explanations of the observed history. [Exact comparisons](wide_transfer/offline-delay-with-nuisance-dec14.csv) · [Reproduction](wide_transfer/offline_delay_with_nuisance.py)
