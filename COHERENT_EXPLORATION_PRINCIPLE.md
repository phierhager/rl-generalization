# Explore choices at the scale of reusable decisions

The interval-coloring results expose a difference between finding a useful decision boundary and composing enough useful choices to earn a sparse terminal reward. On the same protected trajectories, a reusable feedback table could continue after public observations diverged from a successful recorded sequence. [Live and fixed-law development](WIDE_TRANSFER_COHERENT_EVENT_COMPOSITION_DEVELOPMENT.md)

Consider a fixed environment with external randomness drawn before the episode. A target policy can be written as a common action choice for each observable context it visits. Hold its external randomness fixed and let $T$ be the number of decisions and $K$ the number of distinct contexts on its resulting trajectory. With $m$ eligible commands at each decision, assigning actions independently at every time matches that trajectory with probability $m^{-T}$. Sampling a new action once per context and keeping it for the duration of the episode matches the trajectory with probability $m^{-K}$. Agreement on the target's visited contexts is sufficient for agreement on the whole coupled trajectory, since both policies then choose the same next action wherever that trajectory goes. If the number of allowed actions varies, each expression is the product of the reciprocal counts of actions at the corresponding times or contexts.

When matching the target is sufficient for terminal success, these are lower bounds on success under the two acquisition rules. For independent protected resets, a per-reset success probability $p$ yields at least one success with probability $1-(1-p)^n$ after $n$ resets. With three commands and four distinct contexts, the exact reset counts for 95% probability of at least one match are below.

| Decisions that must match | Independent action at every decision | One random action per context |
| ---: | ---: | ---: |
| 4 | 242 | 242 |
| 8 | 19,654 | 242 |
| 12 | 1,592,054 | 242 |
| 16 | 128,956,450 | 242 |

This calculation is exact for the fixture in which matching every chosen action is required. Multiple winning feedback tables or trajectories increase the chance of success. A context that merges two histories requiring different actions gives a same-context table zero probability of matching that target, regardless of the number of trials. A finer history summary can remove the contradiction, at the cost of increasing the number of distinct assignments that exploration must resolve. [Independent validation of memory summaries](WIDE_TRANSFER_VALIDATED_MEMORY_WINDOW_DEVELOPMENT.md)

There is also a limit if the only evidence is success or failure at the end. Suppose exactly one of $m^K$ feedback tables succeeds, every other complete table produces the same protected observations, and the correct table is sampled uniformly. On the branch where all trials fail, any algorithm tests at most $n$ distinct tables in $n$ trials. Therefore its probability of discovering the correct one is at most $\min(1,n/m^K)$. Randomizing among complete tables can reduce the cost of repeated decisions. Further improvements require observable information that distinguishes groups of possible tables before a success.

A positive protected trajectory establishes that its chosen sequence worked in that reset. Certifying a reusable controller requires whole-policy evidence on fresh resets, because the same table can encounter different contexts after an edit or a stochastic transition. The resulting testable principle is that exploration cost depends on how many distinct decision-relevant choices remain unresolved and whether the data can distinguish their reusable contexts. Task duration matters separately through the cost and consequences of each trial. [Offline limits on interacting departures](OFFLINE_SPARSE_POLICY_DEPARTURES.md)
