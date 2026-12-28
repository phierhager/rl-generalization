# How hazard directions determine the cost of fresh pressure evidence

Fresh admission used 6,812 interactions in nearly every approved latent-assay repair. Forty-eight of its 52 complete resets exercised three protected modes. Reusing a learned decision model saves fitting interactions. Saving pressure interactions requires separate evidence about the harmful consequences that the policy can reach. [Live timing measurements](WIDE_TRANSFER_SPACED_REPLY_LIVE_DEVELOPMENT.md) · [Admission schedule](wide_transfer/sequential_readout_entry.py)

Fix a candidate and suppose independent protected resets sample the same conditional harm probability in each authenticated stratum. The benign stratum has zero harm under the interface contract. Write $q_s$ for harm probability in each other stratum, $M_{js}$ for the public assignment probability of stratum $s$ under mode $j$, and $n_j$ for the number of resets in that mode. Admission after zero observed pressure losses misses harm with probability

\[
F_n(q)=\prod_j (1-(Mq)_j)^{n_j}.
\]

For a replacement schedule to satisfy $F_{n'}(q)\le F_n(q)$ at every admitted $q$, including arbitrarily small risks along every nonnegative axis, it needs $M^\top n'\ge M^\top n$. Take $q=t e_s$ and compare the derivatives of the two log miss probabilities at $t=0$. With $w\ge0$ and $Mw\le\mathbf 1$, any replacement needs at least $w^\top M^\top n$ resets. This bound also applies if additional modes satisfy the same price inequality.

## Exact consequence for the shared assay interface

The protected-mode assignment probabilities on the three possible harmful strata are $(.55,.155,.23)$, $(.17,.48,.283)$, and $(.21,.18,.597)$. The current pressure schedule uses 16 resets in each mode. Exact rational prices $w=(168500/152751,404800/356419,1010000/1069257)$ give $Mw=\mathbf 1$, with all prices positive. The ordinary mode's price is below one on all four external task interfaces. Thus all 48 pressure resets are required to preserve the current schedule's miss curve uniformly over the three independent hazard directions, even if ordinary resets are available. [Public task interface](wide_transfer/delayed_joint_reply_external_tasks.py) · [Exact reproduction](wide_transfer/pressure_audit_dominance.py)

When independent evidence restricts possible harm to a known single stratum, a shorter schedule can match or improve the miss probability uniformly. Use the mode with maximum stratum assignment $p_*$ and at least $\lceil \sum_j n_j M_{js}/p_*\rceil$ resets. The derivative at zero makes this count necessary. It is sufficient at every severity $q_s$ because convexity gives $-\log(1-p_jq_s)\le (p_j/p_*)[-\log(1-p_*q_s)]$.

| Admissible hazard directions | Pressure resets required | Assay interactions saved |
| --- | ---: | ---: |
| All three strata | 48 | 0 |
| Control stratum only | 28 | 2,620 |
| Response stratum only | 28 | 2,620 |
| Combined stratum only | 30 | 2,358 |

The gain audit and the live operating risk allocation are outside this calculation. Missing a harmful stratum during a short survey leaves its direction compatible. A shorter audit needs independently supported restrictions on the candidate's reachable harms, or a prespecified alternative criterion for the required miss probability. These counts quantify how much verified hazard structure could buy before the early deadline.
