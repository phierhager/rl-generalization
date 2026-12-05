# Offline improvement frontier pilot

## Improvement with zero target examples

This comparison uses terminal reward, absorbing dynamics, a 12-step commitment, and 4,096 logged transitions per source action. The 128 datasets contain zero target examples of any alternative. A 0.12 reduction in retention reverses the value of these alternatives while leaving all the logs identical. Gains and action mass below average over all draws, including reference-policy fallbacks.

| Rule | Deployments when transfer holds | Harmful deployments when transfer holds | Gain when transfer holds | Unsupported action mass when transfer holds | Harmful / deployed under shift | Gain under shift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Target-only bound | 0 | 0 | 0.000 | 0.000 | 0 / 0 | 0.000 |
| Plug-in model | 128 | 0 | +0.262 | 0.873 | 128 / 128 | −0.323 |
| Exact-transfer bound | 126 | 0 | +0.258 | 0.860 | 126 / 126 | −0.318 |
| Bound allowing 0.12 shift | 0 | 0 | 0.000 | 0.000 | 0 / 0 | 0.000 |

The exact-transfer rule reached 98.4% of the oracle gain when its assumption held. The upper endpoint of the descriptive 95% Wilson interval for harm among its 126 deployments in that world was 3.0%. The shifted world shows what happens when the same tight bound is applied to an invalid model class.

Direct evidence changed the result. With 64 target samples per action, exact transfer still made 126 harmful deployments in the shifted world. With 4,096 target samples per action, all eight exact-transfer intersections detected a conflict on every shifted draw. The resulting rule used the target intervals and abstained. In the invariant world at that same target sample size, the target-only bound deployed on 127 of 128 draws with mean gain +0.260.

Source sample size also mattered at zero target coverage. Reducing the source count to 256 made exact transfer abstain in the primary invariant setting. The plug-in rule still deployed, with action disagreement 36.6% across pairs of distinct draws, compared with 0% at 4,096 source samples.

The reward and recovery variants show how consequences determine whether the same width of transition uncertainty is tolerable. With dense reward and recovery of 0.35, even the bound allowing 0.12 shift certified a full-rate 12-step commitment on every invariant draw, with gain +0.259. With terminal reward and the same recovery, it abstained on all draws. The exact-transfer rule reached the full-rate empirical frontier in both tasks.

## Model error and plan duration

For a fixed policy taking the same alternative at rate 1/2, the shifted terminal task produces the following plug-in value overestimation. The task horizon stays at 12 while the policy changes how long it relies on the extrapolated transition. Every plan uses the reference policy for the rest of the episode.

| Commitment steps | Absorbing state | Recovery probability 0.35 |
| ---: | ---: | ---: |
| 1 | +0.0304 | +0.0002 |
| 4 | +0.1169 | +0.0017 |
| 12 | +0.3207 | +0.1184 |

At a 24-step full commitment the absorbing-state error fell to +0.2782 as terminal probabilities in both models decayed. How long an error persists and how it affects terminal value both matter when predicting compounding.

## Maximization bias at fixed policy quality

All 32 alternatives in this control have the same true gain of −0.0223. Each row uses 2,048 draws. Search over more alternatives increases predicted gain even though every candidate has the same true value.

| Source samples per alternative | Search budget | Mean optimism from selection | Plug-in false acceptance | Joint bound false acceptance |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 1 | 0.0000 | 38.7% | 0% |
| 64 | 32 | +0.2821 | 100% | 0% |
| 512 | 1 | 0.0000 | 30.5% | 0% |
| 512 | 32 | +0.1015 | 100% | 0% |

These are controlled results for one two-state dynamics template, known rewards and baseline dynamics, and simple plans. The reference transitions and structural shift bounds are supplied to the model. The confirmatory study in the protocol specifies how to test prediction across held-out environment families and algorithms. [Registered protocol](PROTOCOL.md)
