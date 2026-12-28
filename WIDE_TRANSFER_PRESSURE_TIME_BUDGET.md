# Allocate protected checks against a time budget

An arbitrary-time edit can affect an in-progress episode before the next protective decision. It can also change which protected mode exposes the fault. A charged safety budget can account for both effects when the relevant hazard and detection bounds have support. [First-loss timing bound](WIDE_TRANSFER_MONITORING_CLOCK_BOUNDS.md) · [Stratified pressure allocation](wide_transfer/pressure_role_frontier.py)

For a persistent fault direction $f$, suppose the operating harm probability in the in-progress episode is at most $b_f$. For every subsequent eligible history, an operating episode has harm probability at most $h_f$ and a protected reset in mode $m$ detects and withdraws with probability at least $d_{fm}$. Assume the role and mode choice is independent of the fault outcomes conditional on the past. Let $x_m$ be the ratio of protected mode assignments to operating assignments. Conditioning on the first operating harm or protected detection gives

$$
P_f(\text{operating harm})\ \le\ b_f+(1-b_f)
\frac{h_f}{h_f+\sum_m x_m d_{fm}}.
$$

For a target $\delta$ and $b_f<\delta$, this bound clears the target if

$$
\sum_m x_m d_{fm}\ \ge\ \frac{(1-\delta)h_f}{\delta-b_f}.
$$

Choose nonnegative $x_m$ to minimize $\sum_m c_m x_m$ subject to the constraints for every admitted fault direction. Here $c_m$ is the charged cost of a protected reset. With operating cost $c_{\mathrm{op}}$, the charged operating share is $c_{\mathrm{op}}/(c_{\mathrm{op}}+\sum_m c_m x_m)$. Different reset costs make allocation by test count alone suboptimal. A direction with positive operating harm and no supported protected detection prevents this bound from authorizing positive operating share. If $b_f$ already consumes the allowance, restarting through the verified retreat is a separate requirement from the choice of probe schedule.

The numerical fixture has three fault directions and three protected modes costing 55, 180 and 100 interactions, with 120 interactions per operating episode. The per-operation hazard bounds are 0.10%, 0.15% and 0.04%. The in-progress bounds are 0.50%, 1.50% and 0.50%.

| Allocation | Charged operating share | Largest harm bound |
| --- | ---: | ---: |
| Optimize as if no episode were in progress | 94.16% | 6.43% |
| Equal protected-mode assignment rates | 91.21% | 5.00% |
| Optimize charged allocation including the in-progress episode | 91.89% | 5.00% |

An independent enumeration of the seven feasible program vertices reproduced the optimum, which spends 10.59 protected interactions per operating episode. This is an exact example with specified bounds. In an experiment, a pressure receipt verifies which mode was delivered. Direct evidence about the fault directions supplies $h_f$, $d_{fm}$ and any conditional allowance for an episode that has already started. [Calculation](wide_transfer/pressure_time_budget_envelope.py) · [Fixture](wide_transfer/pressure-time-budget-envelope.csv)
