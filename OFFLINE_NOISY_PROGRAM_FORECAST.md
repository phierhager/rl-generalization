# Forecast the true value of programs selected on noisy returns

In a deterministic reset context, the largest observed return also ranks true program value. For stochastic returns, retain both the distribution of the logged ranking and the expected outcome of the selected program on an independent reset. The distinction matters even when the logger samples complete executable programs and no dynamics model is fitted. [Deterministic forecast](OFFLINE_COMPLETE_PROGRAM_FORECAST.md)

Fix a public context with reset mass $p_x$. For one logged draw let $F_x(r)$ be the joint probability of visiting that context and observing rank at most $r$, where the rank includes the replay tie rule. After $n$ independent draws the probability that rank $r$ is selected in this context is

$$
[1-p_x+F_x(r)]^n - [1-p_x+F_x(r^-)]^n.
$$

Multiply these probabilities by the independent mean return associated with each selected program and average over contexts. Weighting by the logged score instead gives the expected selected fitting return. Their difference isolates optimism from search over stochastic returns. The calculation uses an explicit program-value distribution. An empirical application needs independently repeated returns or a validated noise model. [Exact enumeration](wide_transfer/noisy_program_forecast.py)

Apply this calculation to six disclosed program catalogs under three laws. For underlying normalized program value $v$, a controlled noise channel returns $(1-\sigma)v+\sigma B$, where $B$ is Bernoulli with probability $v$. A repeat means another independent episode at the same public context. The ideal budget assigns repeat episodes to that context without waiting for it to recur.

| Noise weight | Reset budget | Returns per program | Selected fitting return | Independent expected return |
| --- | ---: | ---: | ---: | ---: |
| 0 | 48 | 1 | 76.75% | 76.75% |
| 0.5 | 48 | 1 | 84.55% | 74.79% |
| 1 | 48 | 1 | 94.32% | 60.16% |
| 1 | 192 | 1 | 99.93% | 64.79% |
| 1 | 192 | 2 | 97.33% | 68.66% |
| 1 | 192 | 4 | 86.17% | 69.81% |

At 48 resets, one return per proposal maximized independent expected gain on average for every tested noise weight. At 192 resets with binary returns, four repeats gained 5.02 points over one. At noise weight 0.5 and the same budget, one return kept a 13.10-point advantage over four. The amount of noise and the chance of finding a strong new program both affect the comparison. All 648 exact rows independently reproduced. Nine additional Monte Carlo comparisons agreed within 0.17 points. These calculations isolate proposal quality and leave the live harm criterion to its independent audit. [Full exact grid](wide_transfer/noisy-program-forecast.csv)
