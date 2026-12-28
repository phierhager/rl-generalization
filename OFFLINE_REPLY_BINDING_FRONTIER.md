# Certify an action when the latent labels remain ambiguous

Consider three latent classes and three commitment commands. Protected sensing produces two public reply patterns. The patterns have a one-match interpretation under two different polarity assignments that exchange the two observed latent labels. The log records that command 0 succeeds on the first reply pattern and command 1 fails on the second. The successful command on the second pattern is unobserved. [Reply polarity identification](OFFLINE_EXCLUSIVE_REPLY_IDENTIFICATION.md)

With a one-to-one payoff binding, command 0 is already assigned to the first pattern. The second pattern rules out command 1 through its recorded failure and therefore identifies command 2. Both compatible polarities yield the same decision even though they name the classes differently. If two classes may share an effective command, the same observations also allow command 0 to be the successful action for the second pattern. The two worlds then demand opposite action choices. A third reply pattern can also fail the one-match check under one of the two remaining polarities. Neither prior reply that identifies a decision establishes support for that new pattern. [Enumerated assignments](wide_transfer/offline-reply-bindings.csv)

## Price the evidence that distinguishes conflicting actions

In the paired worlds, retreat pays 0.25, a correct commitment pays 1, and an incorrect commitment pays 0 and counts as harm. Without more evidence, the best common policy gains 3.33% of the oracle improvement under a 5% unconditional harm limit. Adding the 5% harm limit among deployed candidates forces retreat. The useful uncertainty is which commitment earns the payoff on the second pattern.

Give the learner independent protected binary tests of that particular decision. Each test favors the correct command with the probability in the table. Search all deployment and retreat decisions on the total positive test count, including randomized rules, subject to the 5% unconditional and deployment-conditional harm limits in both worlds.

| Protected test accuracy | Queries for at least 80% of oracle gain | Queries for at least 90% |
| ---: | ---: | ---: |
| 65% | Unreached in 16 | Unreached in 16 |
| 75% | 6 | 9 |
| 90% | 2 | 3 |
| 100% | 1 | 1 |

The 65%-accurate tests reach 73.14% of the common oracle gain after sixteen protected queries. The calculation isolates the cost of resolving the action conflict. The one-to-one constraint supplies a usable answer in the first case. A protected intervention is needed when the binding can violate that constraint. These are exact results for the stated pair of worlds and error rates. Delayed rewards and sequential hazard checks require separate evidence. [Frontier calculations](wide_transfer/offline-reply-binding-budget.csv) · [Exact enumeration and linear program](wide_transfer/offline_reply_binding_frontier.py)
