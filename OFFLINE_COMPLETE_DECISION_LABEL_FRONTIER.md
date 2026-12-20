# Bound how quickly complete decisions can be learned across contexts

The irreversible relay offers 2,880 public descriptors and 24 complete crew assignments. Five underlying strength templates generate those descriptors by permuting the crew and leg labels. In Cribbage, 192 public packets each offer nine complete peg pairs. The first live study had no ordinary deployments in either family. This analysis measures how many protected interactions a learner could need when complete-decision rewards cannot be shared across public contexts. [Live results](WIDE_TRANSFER_LIVE_SELECTIVE_SERIAL_RECOVERY_EXTERNAL_RESULTS.md) · [Packet evidence](OFFLINE_CRIBBAGE_PACKET_EVIDENCE.md)

## Give the learner stronger feedback

At the change, independently permute the normalized payoffs among the complete plans of each context. The alternatives preserve each context's payoff multiset, public observations, commitment timing, action effects and zero gain at retreat. They may violate the actual relay strength relation or native scoring. The learner knows each multiset and can execute one complete plan per visited lot. A protected trial reveals its exact grade-free lot payoff. This reveals more than the simulator's single pooled terminal reward. Visits are independent and uniform across the disclosed contexts. Before the edit, every alternative has the same law. Certification and operating costs are omitted, so all post-edit interactions can be spent on this learning problem.

After $n$ distinct labels have been tested in one context, every untested label has posterior mean equal to the mean of the unused values. An optimal decision compares that mean with the best payoff already observed. In acquisition, sampling any untested label reveals a uniform draw from the remaining multiset. Sampling a tested label gives no information. With $m$ plans and multiset $v$, an exact average over indexed subsets of size $n$ therefore gives

$$
L_n(v)=\frac{1}{\binom{m}{n}}\sum_{S:|S|=n}
\max\left\{\max_{j\in S}v_j,\;\frac{\sum_{j\notin S}v_j}{m-n}\right\},\qquad
L_m(v)=\max_j v_j.
$$

Define the empty maximum as zero. For $e$ resets with $\ell$ lots and $g$ independently relabeled contexts, the test context receives $N\sim\mathrm{Binomial}(e\ell,1/g)$ fitting visits. Average $L_{\min(N,m)}$ over those visits and the test context. The result is the exact prior-average optimum with revealed lot labels. It upper-bounds prior-average gain with pooled returns under the same alternatives, so a guarantee uniformly over the alternatives cannot exceed it. This limit is for a frozen policy assessed on new contexts drawn from the same reset law. It measures gain before any operating risk restriction. [Calculation](wide_transfer/complete_decision_label_frontier.py)

## Distinguish observations that share usable payoff evidence

| Assumed sharing after the edit | Maximum mean gain at 32 resets | At 128 resets | First reset count for 80% | First reset count for 90% |
| --- | ---: | ---: | ---: | ---: |
| Independent Cribbage packets | 80.34% | 97.61% | 32 | 69 |
| Independent relay readouts | 20.75% | 21.69% | 6,989 | 8,622 |
| Same relay evidence in correctly decoded crew and leg coordinates | 100.00% | 100.00% | 13 | 15 |

The relay comparison holds its five payoff multisets fixed. With independent readouts, 90% takes 1,163,970 interactions even with exact lot feedback. Correctly grouping and translating the commands by the five templates reduces that idealized requirement to 2,025 interactions. This is a supplied equivalence. The next acquisition comparison has to identify whether such payoff sharing can be checked without a reward table, using pooled returns from deliberate complete assignments. For Cribbage, exact lot labels reach 90% after 9,246 interactions in the independent alternative class. The earlier fitted lower bounds from pooled returns show the additional cost of identifying the candidate's payoff directions even when a candidate is already supplied. [All clocks and crossings](wide_transfer/complete-decision-label-frontier.csv)

Independent enumeration of indexed subsets agreed with the multiplicity calculation for all 197 payoff multisets within $1.4\times10^{-13}$. All 2,880 relay descriptor multisets and both sides of each of the nine threshold crossings were checked. The 48 data rows reproduced with SHA-256 `f271f5d1b01728d53d3003808e0f2aa383f70b58bf2aded2cf6a96d4e9dad34c`.
