# Offline RL generalization

When can a policy trained on offline trajectories improve by taking actions absent from the log? This project measures the frontier between policy displacement and reliable gain over a reference policy. The first experiment varies action coverage, source-to-target transfer, plan duration, and search budget. The second tests whether planning around interactions between deviations can move the frontier outward. [Initial protocol](PROTOCOL.md) · [Follow-up protocol](BLOCK_PROTOCOL.md) · [Results](RESULTS.md)

## Decision rule

Use the worst-case **gain over the reference policy** across a joint confidence set of models. The set should encode which consequences of a missing action can be inferred from related observations and how far that relationship may fail. At each displacement budget, choose the candidate with the highest lower bound on gain. Use the reference policy if that bound falls below the minimum gain. Joint model coverage gives the bound simultaneous validity even when the candidate was chosen by search.

The claim is about **directional coverage**. An action can have zero count while its model features are well constrained by other decisions. For example, in a correctly specified linear model with known features, uncertainty in an unseen query depends on how its feature vector projects onto directions measured in the log. Unmeasured directions need explicit bounds. In the pilot, source actions inform target actions through a stated bound on their difference in transition probabilities. Identical offline logs with opposite signs of improvement illustrate the cost of a wrong transfer assumption.

Plan deviations jointly when their consequences interact. The follow-up compares independent deviations with a policy that can deviate once per block. The two policies use the same evidence and confidence bound. By avoiding repeated deviations within a block, the second policy can take absent actions more often while maintaining a positive lower bound on return.

## What to measure

Track displacement, the estimated gain, and its lower bound together. The distance between the estimate and its bound measures how much plausible error could erase the gain. At fixed displacement, the maximum transfer error that still leaves a positive bound gives a sensitivity threshold with a direct performance interpretation.

One-step prediction errors matter in proportion to where a policy takes the model and how those errors change downstream value. With a common start distribution, the value error for a fixed policy is exactly

$$
J_M(\pi)-J_{\widehat M}(\pi)=\sum_{t=0}^{H-1}
  \mathbb E_{(s,a)\sim d^\pi_{\widehat M,t}}
   \left[(r_M-r_{\widehat M})(s,a)
    +(P_M-P_{\widehat M})V^\pi_{M,t+1}(s,a)\right].
$$

Here `d` is the state-action distribution at an individual step and `V` is the remaining value in the true MDP. The baseline-relative error is the difference of these corrections for the candidate and reference. This motivates measuring uncertainty along the decisions a policy changes, checking how it propagates over the plan, and evaluating maximization bias with matched candidates.

## Reproduce the pilot

Use Python 3.12. The experiment has no external package dependencies.

```bash
python -m unittest discover -s tests -v
python frontier.py --output-dir results
python block_frontier.py --output-dir results
```

The [GitHub Actions workflow](.github/workflows/frontier.yml) runs the tests and both registered seed sweeps. Download the `offline-rl-frontier` artifact from the [workflow runs](https://github.com/phierhager/rl-generalization/actions/workflows/frontier.yml) for the frontier tables, rate curves, fixed-policy errors, search-budget control, and run metadata.
