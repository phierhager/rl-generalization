# Evidence available before reward discovery in two sparse families

The registered logger has a 0.01437% chance of finding any positive payoff on a neutral reset after the resonance observation edit. The probability of finding at least one positive episode is 0.230% in a fresh 16-reset fit and 0.688% in 48 resets. A policy that infers each target from the five earlier public reports attains 99.12% expected oracle-normalized gain. These are exact calculations from the registered environment, before assessing the learner's held-out traces. They concern evidence acquisition in the specified pure law. [Model and predictions](wide_transfer/observation-live-credit-evidence-opportunity.csv) · [Registered environment](WIDE_TRANSFER_OBSERVATION_LIVE_CREDIT_TRANSFER_EXTERNAL.md)

| Resonance observation policy | A positive payoff in one reset | At least one in 16 resets | Expected oracle gain |
| --- | ---: | ---: | ---: |
| Uniform command at each step | 0.00376% | 0.060% | 0.00313% |
| Repeat each two-reading assignment within a reset | 0.01437% | 0.230% | 0.01197% |
| Upper bound when all commitment commands ignore the retained reports and none uses idle | 0.05438% | 0.867% | 0.04534% |
| Public-history Bayes witness with known observation and payoff laws | 99.999999% | 100% to shown precision | 99.1200% |

Each edited commitment symbol identifies a channel and hides its target. The last report precedes the first commitment by at least two idle readings. For the two-reading logger, the preceding reading at a commitment is therefore idle or another commitment symbol. Conditional on the arrival schedule and the logger's assignments, a nonidle commitment is correct with probability one third, independently for each channel and group. Ten correct assignments out of twelve are required. The calculation enumerates the four groups' possible schedules and counts how many commitments share each assignment. It integrates the resulting distribution of idle commands and then the binomial tail. With every commitment nonidle the exact probability is $289/531441$. The Bayes witness pools five noisy public reports for each channel. It has the observation and payoff laws and receives no hidden target labels.

Native LavaGap is sparse for a different reason. The uniform command distribution has a 0.697% chance of clearing at least one of four courses under stationarity and a 0.0876% chance under the alternate goal. The respective probabilities of finding one positive episode in 16 resets are 10.58% and 1.39%. The finite-state calculation propagates positions, headings and waypoint visits through the four actions, draws all 15 native layouts uniformly and includes the 4.5% forward dropout in the dynamics law. Verification checked 3,600 stock MiniGrid decisions across all 15 layouts. [Exact calculation](wide_transfer/observation_live_credit_evidence_opportunity.py) · [Predicted rates for all five laws](wide_transfer/observation-live-credit-evidence-opportunity.csv)

The calculations use independent randomization in neutral fixed-law resets. They quantify the opportunity to observe positive fitting evidence. Retained policies, alternative proposal routes, protected audits, arbitrary-time edits and pressure-conditioned harm require the separate live evaluation.

## What an assumed binding saves in terminal queries

A finite companion model supplies noiseless retained tones and separates knowing the groups of report symbols from knowing which commitment queries use which groups. It fixes the same three roles, three tones, four groups and ten-correct payout gate. A probe assigns a complete set of executable bindings. Each likelihood enumerates all 27 tone combinations per group and combines four independent groups. The role and tone permutations describe an explicit hypothesis class. The learner in the live experiment receives neither those group labels nor the binding classes. [Exact enumeration](wide_transfer/offline_resonance_assignment_opportunity.py)

| Compatible binding model | Whole binding programs | Positive payoff in 16 trials with a single random program | Positive payoff in 16 trials drawing a new program each time |
| --- | ---: | ---: | ---: |
| Known role alignment, shared tone binding | 6 | 17.10% | 94.62% |
| Known role alignment, separate tone bindings | 216 | 8.14% | 32.35% |
| Unknown role alignment, separate tone bindings | 1,296 | 4.65% | 10.65% |

Testing all six shared programs guarantees a positive payoff in the shared model. With all 1,296 bindings possible, even the best of those six programs has mean gain of 3.39% across worlds. It reaches 80% in six worlds. There are 72 worlds where all six shared programs always pay retreat. The best shared program is evaluated with knowledge of the world for this bound. A positive query under a restricted model can coexist with poor gain, and a negative query across all its programs can reflect an omitted binding. [Trial probabilities](wide_transfer/offline-resonance-assignment-opportunity.csv) · [Restricted bank ceilings](wide_transfer/offline-resonance-shared-binding-exclusions.csv)

This comparison isolates a choice the next acquisition test can falsify. Under a shared binding, distinct coherent queries should discover payoff faster than repeated evaluation of one proposal. Evidence of different roles or payoffs must widen the bank before a negative screen is treated as an absence of opportunities. Any resulting policy still faces the independent admission and pressure tests.

## Observable report groups can be identified before their decision roles

Supply the report windows and classify a symbol as dominant when it occurs at least three times within one window. Each latent source emits five reports, so two symbols from the same source cannot both be dominant in a window. A particular symbol has probability $q=0.33321477$ of being dominant at the registered noise rate. Dominance is independent between sources. Across $n$ independent windows, each pair from different sources fails to co-occur with probability $(1-q^2)^n$. There are 27 such pairs. If every one co-occurs, the missing edges identify the three source groups. The union bound gives at least 96.29% recovery from fourteen protected resets and 98.55% from sixteen resets with four windows each. [Group recovery calculation](wide_transfer/offline_resonance_assignment_opportunity.py)

Permuting which source group belongs to which query, and permuting which controller action earns credit for each target, preserves the law of the reward-free public stream. The same observations that support grouping can therefore leave all 1,296 bindings compatible. The terminal query comparison remains necessary even with all source groups identified. An operational learner also has to discover and independently check the report windows used in this calculation.

## A negative screen needs demonstrated power against viable bindings

Until the first positive payoff, a sequence of coherent queries follows the all-negative branch. For this symmetric benchmark, every whole binding program has the same mean chance $p$ of a positive report under the uniform distribution of possible true bindings. The past public inputs along the all-negative branch are available without revealing the true binding. By the union bound, even adaptive selection from that program library has worst-world detection probability at most $np$ in $n$ resets. With unknown role alignment, sixteen queries therefore guarantee at most 11.22% detection, and a 95% detection guarantee requires at least 136 queries. With known roles and separate tone bindings, the corresponding figures are 38.61% and 40 queries. Under a shared tone binding and known roles, all six distinct queries attain complete power in the ideal model. [Exact bounds and finite search](wide_transfer/offline-resonance-assignment-opportunity.csv)

A protected screen that yields all-negative outcomes can reject a structural class at a specified error level only if it had enough power over every viable model in the class. This calculation supplies that power check for the stated finite library. The check identifies when more informative queries or stronger independently validated structure are needed before interpreting abstention as evidence against the class.
