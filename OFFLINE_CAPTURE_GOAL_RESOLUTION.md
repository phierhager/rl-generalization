# How much of the capture goal needs to be observed?

Trailer capture and slosh capture both earn credit by latching near one of four possible targets. Each target is equally likely. Before the irreversible latch, the motion history gives no further evidence about the requested target once the initial report is fixed. This calculation asks which coarsenings of that report retain enough information for near-oracle decisions, even if the controller can place the load at any desired position with zero speed. [Trailer payout](wide_transfer/public_rooted_role_external_tasks.py) · [Slosh payout](wide_transfer/public_program_external_tasks.py)

For a set of targets $T$ compatible with the report, maximize

$$
\frac{1}{|T|}\sum_{t\in T}\max\!\left(0,1-k\max(0,|x-t|-b)\right)
$$

over latch position $x$. Here $b$ is the simulator's capture tolerance and $k$ is the position loss slope. The expression is piecewise linear and its maximum occurs at a breakpoint. Zero speed gives the best possible bound at each position. Average the maxima over the reports and apply the registered 95% assignment cap and mean payout grade to express the result on the study's oracle-gain scale. [Exact calculation](wide_transfer/offline_capture_goal_resolution.py) · [Detailed bounds](wide_transfer/offline-capture-goal-resolution.csv)

| Initial report | Trailer offered gain upper bound | Slosh offered gain upper bound |
| --- | ---: | ---: |
| Full target | 94.34% | 94.38% |
| Target sign only | 94.34% | 82.49% |
| Target magnitude only | 47.17% | 47.19% |
| No target information | 47.17% | 41.25% |

The two same-sign trailer targets have overlapping full-credit regions. The corresponding slosh targets require different positions, and one position can earn at most 87.4% average raw target credit even when the sign is known. Magnitude alone leaves opposing targets, which greatly lowers the value of a common decision. An independent numerical evaluation of the payoff curves reproduced all eight maxima.

If the complete report is missing independently on a fraction of opportunities, even an ideal controller falls below 80% offered gain after that fraction exceeds 30.39% in trailer capture or 27.07% in slosh. The corresponding limits for 90% are 9.19% and 8.25%. These upper bounds concern goal ambiguity. The earlier slosh observation edit concealed speed while retaining the goal report, so that edit requires a motion-state test. [Disclosed feedback results](WIDE_TRANSFER_TRAILER_FEEDBACK_DEVELOPMENT.md)
