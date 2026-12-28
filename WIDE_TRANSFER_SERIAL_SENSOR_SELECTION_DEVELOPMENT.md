# Choose sensing interventions by the outcomes they enable

Directed sensing exposed a useful memory signal in two disclosed tasks. Report availability can still rank a sensor highly when its reports predict a nuisance that never influences the payoff. Give frequency switching two sensors with the same report alphabet, dropout and latent mode dynamics. One reports the oscillator that determines the rewarded decision and the other reports an independent oscillator. Swapping the relevant sensor preserves the law of public reports under a fixed action strategy. A third condition assigns terminal payoff labels independently of both oscillators. [Disclosed task construction](wide_transfer/serial_sensor_selection_development.py) · [Earlier independent-target control](WIDE_TRANSFER_DIRECTED_SERIAL_EVIDENCE_DEVELOPMENT.md#development-results)

Share sixteen protected randomized scouting resets. Infer the timing and signal layout and identify sensors with independently repeated action-conditioned report availability. Compare allocating twenty-four protected fitting resets to the sensor with the highest availability against splitting those resets evenly between the two sensors. Match the cost of sixteen protected screening resets by comparing each offered policy with its probe-matched constant. The evaluation spends twenty-four further resets on the selected policy. Both methods use the same terminal-return estimator. [Acquisition and selection](wide_transfer/serial_sensor_selection_development.py)

Use reserved draw 2328999 and fresh draws 2329000–2329015. Require mean gain of at least 80% and a lift of at least ten oracle points over availability ranking in both relevant-sensor conditions. Require at most one of sixteen screened serial policies in the independent-reward control. Report sensor discovery, selection, fitting and evaluation charges. This is a disclosed fixed-law consequence test under protected interaction. [Matched roster](wide_transfer/serial_sensor_selection_development.py)

## Development results

All 96 arm records reproduced byte for byte. Both methods identified two available sensors on all 48 histories and spent 8,568 interactions scouting, fitting and screening. The complete-policy comparison met all three gates. It selected the decision-relevant sensor on 31 of 32 ordinary histories and used a serial response in 30. Availability ranking selected the relevant sensor and used the serial response in 15 histories. Neither arm selected an adaptive response in any of the sixteen independent-reward histories. [Matched records](wide_transfer/serial-sensor-selection-development.csv)

| Reward source | Availability ranking | Complete-policy comparison |
| --- | ---: | ---: |
| First sensor | 71.09% | 95.90% |
| Second sensor | 74.46% | 96.29% |
| Independent reward | 49.96% | 48.92% |

Both sensors supplied evidence about their own hidden state. The complete-policy return comparison identified which state mattered for a decision at the matched cost. The independent-reward gain remains on the original full-information scale, with a constant public action attaining about one half. [Decision and scoring code](wide_transfer/serial_sensor_selection_development.py)

## Decision information without a payoff intervention

Couple the two productive laws by assigning the same latent bit paths, noise and deadlines to their public sensors. Keep the two independent fair bits fixed to their sensor identities and swap which bit determines the payoff. Preterminal histories then have identical laws. A behavior that issues only sensing commands at the binding decisions also has the same terminal payoff under both laws. Its offline trajectories therefore cannot identify the payoff-relevant sensor.

Even an actor given both latent bits before every decision can match both target actions only when the bits agree. If the bits disagree it matches at most one target. Averaging equally over the two compatible laws bounds the success probability at \(\tfrac12\cdot 1 + \tfrac12\cdot\tfrac12=\tfrac34\). The worse law cannot exceed that average. Equal randomization on disagreements attains the bound with both bits supplied, so more accurate sensing alone cannot cross 75% of the known-law gain in this information class. Positive payoff feedback under the binding decisions distinguishes the laws. [Matched outcome test](wide_transfer/serial-sensor-selection-development.csv)
