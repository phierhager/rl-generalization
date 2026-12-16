# Executed actions carry a decision-relevant state across reports

The registered syndrome task separates a frame's current parity from a persistent latch. Let $p_t$ be the three-bit parity and $\ell_t$ the latch. The correct binary command is $p_t\oplus\ell_t$, and executing command $a_t$ updates the latch to $\ell_{t+1}=\ell_t\oplus a_t$. The episode needs eight correct commitments out of nine to pay. The analysis below uses the task law and hypothetical execution errors. It uses no held-out performance data. [Task law](wide_transfer/live_frame_memory_external_tasks.py)

Grant the exact current parity and allow a different mapping at each commitment. Without cross-frame memory, the best attainable expected gain is $73/2304$, or 3.17%. A finite dynamic program propagates counts for each latch value and zero or one error under the two equally likely parities. At each commitment it chooses among four binary maps. The other two command options leave the latch unchanged and always fail. A zero command has the same latch effect and can succeed, so those options can be dropped from the maximization. Any extra report details independent of past commitments can supply randomness within a parity class. The expected payoff is linear in the action probabilities at any one commitment, so deterministic maps suffice for the optimum. [Exact dynamic program](wide_transfer/offline_syndrome_latch_bound.py)

## When the record stops identifying the latch

Without execution discrepancies, tracking the parity of executed actions and storing the previous measured parity give the same latch. Suppose instead that the delivered binary command independently flips with probability $q$ and the controller observes only its request. The cumulative parity of command errors becomes the difference between the true and reconstructed latch. A command error can therefore persist across many later commitments. When each executed binary command is authenticated before the next decision, the state update can absorb the flip and its effect on correctness is local to that commitment.

Each public bit has the registered nominal 0.15% error rate under this calculation. The table gives the exact expected gain at three horizons with the same one-miss allowance. The longer horizons and command-error rates are analytical perturbations.

| Commitments | Command flip probability | Gain with executed-command history | Gain with requested-command history |
| --- | ---: | ---: | ---: |
| 9 | 1% | 98.02% | 91.76% |
| 18 | 1% | 96.15% | 83.73% |
| 36 | 1% | 89.66% | 69.37% |
| 9 | 5% | 88.37% | 66.79% |
| 18 | 5% | 72.52% | 42.94% |
| 36 | 5% | 40.60% | 17.52% |

The same per-command error rate yields different long-horizon gains depending on whether the learner can reidentify the state after a mistake. A falsification check on actuator semantics can be more informative than another current-frame sensor check when the controller's memory carries errors forward. The calculation concerns expected gain under the declared error process. Operational harm and withdrawal need independent checks. [Exact gain curves](wide_transfer/offline-syndrome-latch-bound.csv)
