# Identify the dependence that controls repeated deviation risk

A behavior policy might expose a particular hazard at most once per trajectory. Its complete logs can identify the single-exposure hazard rate and leave the dependence between repeated exposures unresolved. A candidate policy that exposes the same hazard many times needs evidence about that dependence. [Exact frontier calculations](wide_transfer/offline-shared-hazard-frontier.csv)

Consider two compatible models with a 0.4% hazard probability for each exposed decision. In the episode-shared model, one latent draw determines the hazard at every exposed decision. In the independent model, each exposed decision gets a fresh draw. For a schedule with $k>0$ exposed decisions, episode harm has probability 0.4% in the shared model and $1-.996^k$ in the independent model. The complete behavior law agrees in both models when it exposes at most once. The two models can therefore agree on ordinary coverage, forecasting accuracy at observed exposures, and expected short-probe results.

| Horizon | Maximum deterministic displacement consistent with both models | Harm if every decision is exposed in the independent model |
| ---: | ---: | ---: |
| 16 | 75.00% | 6.21% |
| 32 | 37.50% | 12.04% |
| 64 | 18.75% | 22.63% |
| 128 | 9.38% | 40.13% |

The 5% target allows at most twelve exposed decisions under the independent model. In the example the candidate earns $0.75k/H$ above the reference when no hazard occurs and loses 0.20 if it occurs. Repeated deviation can have a positive expected gain and violate the harm budget. Randomized policy mixtures also have sharp frontiers. With unconditional harm, the largest displacement in this example mixes the all-deviation policy with the reference. With harm measured among exposed histories, it mixes the all-deviation policy with the one-deviation policy. Concavity of $1-.996^k$ gives those extrema. Independent linear optimization reproduced the two mixture frontiers at all four horizons. [Deterministic and randomized frontiers](wide_transfer/offline-shared-hazard-frontier.csv)

A protected paired challenge would observe two exposures in one episode. Discordant outcomes have probability $2(.004)(.996)$ under independent draws and zero under episode-shared draws. In this example, 375 independent paired trials give at least a 95% chance of seeing discordance when the independence law holds. A discordant result rejects the shared model. Without one, the evidence can still support both mechanisms. The relevant evidence is the joint behavior of the interventions the candidate plans to compose.

## Keep shared nuisance uncertainty inside the comparison

When two policies' returns depend on the same uncertain parameter $p$, subtract their expected returns at the same $p$ before minimizing. For polynomial expected returns, write the difference in the Bernstein basis on the allowed parameter interval. The value lies between the smallest and largest coefficients. Subdividing the interval tightens that enclosure. This bounds the decision direction even when absolute policy values remain uncertain.

In one exact two-event example, separate extrema for the candidate and reference imply a lower gain of −0.30. Keeping the shared parameter inside the difference guarantees at least +0.125. In another, gain is $0.20-1.60p(1-p)$. Both endpoint models give +0.20 and the interior gives −0.20. A check of extreme model parameters is valid only with a shape condition that places the worst return difference at an endpoint. [Exact gain examples](wide_transfer/offline-shared-model-gain-bounds.csv) · [Implementation](wide_transfer/offline_shared_hazard_frontier.py)
