"""Compute an exact horizon-dependent error budget for a hidden context effect."""

import argparse
from fractions import Fraction as F
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv


START = 0, 0
STATES = tuple(product(range(2), repeat=2))
HORIZONS = 1, 4, 8, 16, 32, 64, 128


def flip_probability(context, action, alternative):
    if not alternative or action == 0:
        return F(1, 10)
    return F(2, 5) if context == 0 else F(0)


def transitions(state, action, alternative):
    bit, context = state
    flip = flip_probability(context, action, alternative)
    return (((bit ^ action, context), 1 - flip), ((bit ^ action, 1 - context), flip))


def reward(state, action):
    bit, context = state
    return (F(1) if context == 0 else F(1, 10)) if bit ^ action == context else F(0)


def action_value(previous, state, action, alternative):
    return reward(state, action) + sum(mass * previous[successor] for successor, mass in
                                        transitions(state, action, alternative))


def values(policy, horizon, alternative):
    sequence = [dict.fromkeys(STATES, F(0))]
    for remaining in range(1, horizon + 1):
        sequence.append({state: action_value(sequence[-1], state, policy(state, remaining), alternative)
                         for state in STATES})
    return sequence


def nominal(state, _remaining):
    return state[0] ^ state[1]


def reference(_state, _remaining):
    return 0


def robust_plan(horizon):
    previous, choices = dict.fromkeys(STATES, F(0)), {}
    for remaining in range(1, horizon + 1):
        scores = {state: [min(action_value(previous, state, action, alternative) for alternative in (False, True))
                          for action in range(2)] for state in STATES}
        choices.update({(state, remaining): max(range(2), key=options.__getitem__) for state, options in scores.items()})
        previous = {state: max(options) for state, options in scores.items()}
    return lambda state, remaining: choices[state, remaining], previous[START]


def signed_error(sequence, horizon, occupancy_alternative):
    distribution, signed, absolute = {START: F(1)}, F(0), F(0)
    for remaining in range(horizon, 0, -1):
        following = dict.fromkeys(STATES, F(0))
        for state, probability in distribution.items():
            bit, context = state
            action = nominal(state, remaining)
            predicted = flip_probability(context, action, False)
            actual = flip_probability(context, action, True)
            continuation = sequence[remaining - 1]
            sensitivity = continuation[bit ^ action, 1 - context] - continuation[bit ^ action, context]
            error = probability * (predicted - actual) * sensitivity
            signed += error
            absolute += abs(error)
            for successor, mass in transitions(state, action, occupancy_alternative):
                following[successor] += probability * mass
        distribution = following
    return signed, absolute


def evaluate(horizon):
    base = values(reference, horizon, False)[-1][START]
    assert base == values(reference, horizon, True)[-1][START]
    forecast = values(nominal, horizon, False)
    actual = values(nominal, horizon, True)[-1][START]
    risk, upper = signed_error(forecast, horizon, True)
    _, nominal_upper = signed_error(forecast, horizon, False)
    assert forecast[-1][START] - actual == risk and upper >= abs(risk)
    robust, lower = robust_plan(horizon)
    robust_worst = min(values(robust, horizon, alternative)[-1][START] for alternative in (False, True))
    assert robust_worst >= lower >= base
    return dict(horizon=horizon, nominal_gain=float((forecast[-1][START] - base) / horizon),
                alternative_gain=float((actual - base) / horizon), signed_error=float(risk / horizon),
                directional_error_bound=float(upper / horizon), nominal_occupancy_budget=float(nominal_upper / horizon),
                robust_certified_gain=float((lower - base) / horizon),
                robust_worst_gain=float((robust_worst - base) / horizon))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, [evaluate(horizon) for horizon in HORIZONS])
