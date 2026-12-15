# How much evidence distinguishes two complete policies?

Consider two candidate policies with binary terminal returns. In one world the first earns success with probability $(1+\delta)/2$ and the second with $(1-\delta)/2$ on observable disagreement contexts. The two probabilities swap in the other world. On agreement contexts both earn one half. Assume independent protected resets and that disagreement is known from the public reset before either policy acts. If disagreement occurs on fraction $q$ of resets, the marginal gain difference is $q\delta$. [Disclosed disagreement comparison](WIDE_TRANSFER_PROGRAM_DISAGREEMENT_SCREEN_DEVELOPMENT.md)

With $n$ outcomes from each policy, choose the one with the higher measured success rate. Under the world where the first policy wins on disagreement, its success count plus the second policy's failure count is binomial with $2n$ draws and success probability $(1+\delta)/2$. The exact ranking accuracy is the probability of more than $n$ successes plus half the probability of a tie. A screen using all returns substitutes the diluted effect $q\delta$ for $\delta$.

Holding the overall difference at five points, compare complete evaluations charging 104 interactions with a screen that pays two interactions to retreat immediately on agreement. Choose a required balanced sample count and guess if the screen cannot complete that count by its deadline. The number of agreement resets before gathering the stipulated disagreements has a negative binomial law. The deadlines below minimize paid interactions over the fixed count choices at each target accuracy. [Exact power and budget calculation](wide_transfer/conditional_program_screen_power.py)

| Disagreement probability | Conditional return difference | Ranking accuracy with eight informative outcomes per policy | Interactions for 90% correct | Interactions for 95% correct |
| ---: | ---: | ---: | ---: | ---: |
| 100% | 5 points | 57.81% | 68,432 | 112,528 |
| 50% | 10 points | 65.35% | 17,528 | 28,796 |
| 20% | 25 points | 84.15% | 3,086 | 5,090 |
| 10% | 50 points | 98.27% | 1,062 | 1,434 |

The screen based on all returns needs the first row's larger budget under every mixture because the overall effect is the same. Agreement filtering helps most when a rare decision has a large conditional consequence. It leaves a genuinely small conditional effect difficult to rank after limited experience. Separate protection and gain evidence are needed for deployment. [Full exact grid](wide_transfer/conditional-program-screen-power.csv)
