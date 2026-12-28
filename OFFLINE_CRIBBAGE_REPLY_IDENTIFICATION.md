# Check the action meaning that the public readback misses

The second public readout in the disclosed Cribbage task identifies the physical first command. The reply first affects observable data in the terminal reward. After identifying the first command remapping, six different reply bindings still produce the same public trajectories up to terminal reward. This limits what an action readback can establish about a complete candidate. [Task source](wide_transfer/live_selective_serial_recovery_external_tasks.py) · [Candidate-capacity diagnostic](WIDE_TRANSFER_DISCLOSED_CANDIDATE_CAPACITY_RESULTS.md)

## Compute the gain supported by readback alone

Let $v_x(a,b)$ be the exact grade-free payoff of physical peg choices $a,b$ in packet $x$. Give the learner the original payoff table and the current first-command binding. Let the same unknown permutation $\sigma$ map each raw reply label to a physical reply across all packets. For an arbitrary randomized policy, its worst gain over the six possible $\sigma$ is at most its average over a uniform $\sigma$. This average is bounded by

$$
\frac{1}{192}\sum_x \max_a \frac{1}{3}\sum_b v_x(a,b).
$$

The policy that selects the maximizing first peg and randomizes uniformly over raw replies attains this bound in every allowed law. Its exact robust gain is **75.59%**, below both the 80% and 90% targets even with all 192 original payoff tables supplied. A separate linear program over the 1,728 possible packet-level decisions confirmed the same optimum. For a supplied oracle archive transported on the assumption that both stages use the identified remapping, the possible gains range from 59.12% to 100%. Eight matched simulator fixtures preserved all public readings and delivered commands across all six reply laws, with the computed terminal returns. [Exact calculation and replay](wide_transfer/cribbage_reply_identification.py)

## Use one complete protected reset to challenge each binding

The supplied archive earns unit credit in each packet under the correct binding. The task's known grades lie between 0.985 and one, so the correct plan always earns at least 0.985 of grade-free oracle gain on a complete reset. An incorrect mapping can clear that floor only if the total ungraded payoff loss across twelve independent packets is at most $12(1-0.985)$. Counting that event with losses rounded down gives an upper bound on its probability. An independent count over payoff multiplicities reproduced every bound. [Exact probabilities](wide_transfer/cribbage-reply-identification.csv)

| Physical reply permutation after transport | True archive gain | Upper probability of clearing the protected floor |
| --- | ---: | ---: |
| Correct mapping | 100.00% | 100% |
| Swap replies 0 and 1 | 82.81% | 0.27992% |
| Swap replies 0 and 2 | 69.48% | 0.00132% |
| Swap replies 1 and 2 | 67.51% | 0.00038% |
| Cycle replies 0 to 1 to 2 | 60.69% | Below 0.000001% |
| Cycle replies 0 to 2 to 1 | 59.12% | Below 0.000001% |

Testing all six complete bindings costs at most 804 charged interactions. The chance that any wrong binding clears the floor is at most **0.282%** over this declared edit class. This figure concerns reply identification with a supplied oracle archive and the known grade bound. Obtaining an archive of that quality and checking operating harm are separate empirical requirements. The six result rows reproduced byte for byte with SHA-256 `af17572b29c2be4abf792a8a373a72400ef398d865131b6e317475a434a641c5`.
