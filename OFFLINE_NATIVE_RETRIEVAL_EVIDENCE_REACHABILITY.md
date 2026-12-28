# Locate the missing payoff evidence in native retrieval

The held-out native UnlockPickup service produced zero above-reference pre-edit fitting episodes across the recorded repeated scouts and never began a post-edit fit. Its public-history witness could solve the same mechanism. This follow-up measures the chance of reaching each physical prerequisite within the first 54-interaction course. It uses the disclosed native simulator as a transition oracle. [Held-out acquisition result](WIDE_TRANSFER_LIVE_REPORT_GROUP_EXTERNAL_RESULTS.md)

## Why independent commands upper-bound a repeated scout

Within one stationary course, the public report identifies the state that determines the next report and command effect. The budget changes how long the course is allowed to run. A repeated scout samples an independent uniform command when it first sees a pair of current and previous readings, then repeats that command on future visits. If such a pair recurs before a payoff, the deterministic course cycles until cutoff. A successful repeated-scout path therefore uses distinct pairs, and each such path has the same probability under independently sampled commands. Summing their probabilities gives

$$
P(\text{repeated scout earns a payoff})=
P(\text{independent commands earn a payoff before any pair recurs})
\le P(\text{independent commands earn a payoff}).
$$

The argument applies to the original stationary course and the deterministic objective edit. It uses a fresh scout assignment at the start of the first course. In a later course the scout can retain assignments, and a stochastic transition can break a cycle.

## Measure the contribution of preparation

For each of 64 fresh layouts, enumerate reachable public states under the original protected command choices using native transitions. Propagate the uniform-command distribution through the course. Test both the stationary payoff and the disclosed objective that also requires visiting the marked area. In a second comparison, follow the existing public witness until it picks up the key, opens the door, or drops the key. Charge those actions, then use independent uniform commands for the rest of the same course. Verify the witness and random continuations from the initial and opened-door states against the unmodified native task at every layout and law. [Exact propagation and native replays](wide_transfer/native_retrieval_evidence_reachability.py)

| Preparation from the public witness | Average commands charged | Stationary payoff probability | Changed-objective payoff probability |
| --- | ---: | ---: | ---: |
| None | 0.00 | 0.0769% | 0.0056% |
| Pick up key | 3.97 | 0.4428% | 0.0611% |
| Open door | 9.30 | 6.2569% | 1.7540% |
| Drop key | 11.30 | 8.7324% | 2.3511% |

From an unprepared start, independent commands picked up the key in 36.24% of courses, opened the door in 3.28%, and dropped the key in 2.45%. The objective required another condition for payout while leaving those three rates the same. The shortest payoff path ranged from 11 to 21 commands under the stationary objective and from 15 to 25 under the changed objective. The witness earned a payoff on all 128 layout and law combinations. A fresh repeated scout earned zero payoffs in the 8,192 first-course trials per law.

The biggest measured improvement came from reaching the opened-door state before random exploration. This state can be recognized from public transition evidence many interactions before return arrives. Preparing it substantially improved discovery and left most courses without a payoff under random continuation. The result separates a reusable transition milestone from the extra structure needed to satisfy a new objective. It concerns first payoffs from protected exploration and provides no evidence about deployment harm or a frozen learner's transfer. All 640 rows independently reproduced byte for byte. [Complete layout results](wide_transfer/native-retrieval-evidence-reachability.csv)
