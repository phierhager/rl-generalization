# Bound the risk of an edit between protected checks

On disclosed storage and rank-selection draws, a shorter circuit interval reduced median withdrawal time from 3,131 to 481 interactions among the histories where the circuit fired. It reduced mean ordinary cumulative gain from 40.37% to 34.66%. Both schedules ended with zero active adverse policies on those draws. A final-clock withdrawal statistic leaves early operating harm and the cumulative service cost unresolved. [Disclosed comparison](WIDE_TRANSFER_UNCOVERED_PRESSURE_DEVELOPMENT.md)

## A risk bound for a persistent change

Suppose that a hidden edit has occurred and the policy remains active. Conditional on any history with neither detection nor harm, each subsequent operating episode has harm probability at most $h$, and each independently authenticated protected probe detects the fault with probability at least $d$. The protection contract makes probes harmless for the deployment event being counted. A detection withdraws the policy immediately. These bounds may depend on the proposed policy and the class of faults. They require support on histories that the monitor could actually reach after the edit.

For a deterministic schedule with at most $k$ operating episodes before each probe, put $u=1-(1-h)^k$. At the worst edit phase, just after a completed probe, each block has at most probability $u$ of operating harm. If harm did not occur, the next probe has probability at least $d$ of ending the exposure. Iterating the conditional recursion gives

\[
 P_{\mathrm{periodic}}(\text{harm before withdrawal})
 \le \frac{u}{d+(1-d)u}.
\]

For an independently randomized schedule that operates with probability $p$ before observing the next outcome, the corresponding bound is

\[
 P_{\mathrm{random}}(\text{harm before withdrawal})
 \le \frac{p h}{p h+(1-p)d}.
\]

Each expression is attained by a process with constant conditional probabilities and immediate withdrawal. Truncating the service can only remove exposure. The randomization claim allows the edit to depend on past public history. It requires the next role draw to be unavailable to the law that places the edit. The formula starts at the first role choice after the change. If the edit arrives inside an operating episode with conditional probability of harm at most $b$ before that choice, the overall bound is $b+(1-b)P_{\mathrm{random}}$. A change invisible to all protected probes has $d=0$ and can persist through every check. With $h>0$, no positive open-ended operation rate gives a uniform bound below one in that class.

## Quantify the safety and service trade-off

At equal mean numbers of operating episodes per probe, $p=k/(k+1)$. The risk odds are $( (1-h)^{-k}-1)/d$ for the worst periodic phase and $kh/d$ for randomization. The periodic odds are at least as large by Bernoulli's inequality. When both episode types cost the same, the maximum randomized operating fraction under a risk limit $\delta$ is $\delta d/[\delta d+(1-\delta)h]$. A 90% operating fraction and a 5% risk limit require $h/d\le 1/171$. For different episode costs, compare schemes at equal charged operating share. Protected probes never earn operating gain, and imperfect policies or time spent in repair further reduce cumulative gain.

| Harm bound per operating episode | Detection bound per probe | Periodic bound at 90% operation | Random bound at 90% operation | Randomized operation cap at 5% risk |
| ---: | ---: | ---: | ---: | ---: |
| 0.10% | 25% | 3.49% | 3.47% | 92.94% |
| 0.10% | 80% | 1.12% | 1.11% | 97.68% |
| 0.50% | 25% | 15.58% | 15.25% | 72.46% |
| 0.50% | 80% | 5.45% | 5.33% | 89.39% |
| 1.00% | 25% | 27.47% | 26.47% | 56.82% |
| 1.00% | 80% | 10.58% | 10.11% | 80.81% |

These are exact evaluations of hypothetical conditional probabilities. For a prospective comparison, audit candidate operation and protected detection separately under the same admissible change family. A bound can use an upper envelope for $h$ and a lower envelope for $d$ over reachable fault directions. Averages across easy and hard directions can hide a low-power probe. If those envelopes cannot be identified from the permitted interventions, the formulas quantify which operating shares require stronger evidence. The next experimental comparison would match charged operating share and estimate the chance of harm before withdrawal across random and fixed edit phases. [Exact calculation](wide_transfer/monitoring_clock_risk.py)
