"""Calculate the predictive delay signal from the registered binary latch task."""

import argparse
from collections import defaultdict
from itertools import product
from math import log
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.protected_excitation_external_tasks import COMMANDS, LatchExchange


SLIP, SWITCH = .0009, .004
STATES = tuple(product(range(2), repeat=2))


def kernels():
    actions = np.zeros((len(COMMANDS), len(STATES), len(STATES)))
    for index, command in enumerate(COMMANDS):
        for i, state in enumerate(STATES):
            first, second = LatchExchange.apply(state, command, False)
            actions[index, i, STATES.index((first, second))] = 1. - SLIP
            actions[index, i, STATES.index((first, 1 - second))] = SLIP
    marginal = actions.mean(axis=0)
    system = marginal.T - np.eye(len(STATES))
    system[-1] = 1.
    rhs = np.array([0., 0., 0., 1.])
    return actions, marginal, np.linalg.solve(system, rhs)


def readings(first_time, second_time, action_time, actions, marginal, initial):
    start = min(first_time, second_time, action_time)
    finish = max(first_time, second_time, action_time)
    active = {(state, None, None, None): float(weight) for state, weight in enumerate(initial)}
    for time in range(start, finish + 1):
        following = defaultdict(float)
        for (state, first, second, action), weight in active.items():
            seen_first = state if time == first_time else first
            seen_second = state if time == second_time else second
            if time == action_time:
                for index, kernel in enumerate(actions):
                    next_state = kernel[state] if time < finish else np.eye(len(STATES))[state]
                    for next_index, probability in enumerate(next_state):
                        if probability:
                            following[next_index, seen_first, seen_second, index] += weight * probability / len(COMMANDS)
            else:
                next_state = marginal[state] if time < finish else np.eye(len(STATES))[state]
                for next_index, probability in enumerate(next_state):
                    if probability:
                        following[next_index, seen_first, seen_second, action] += weight * probability
        active = following
    return active


def outcome(delay, changed, conditional_delays=False):
    actions, marginal, initial = kernels()
    law = defaultdict(lambda: np.zeros(8))
    for target, next_target in product(range(2), repeat=2):
        current_lag = LatchExchange.lag(target, changed)
        next_lag = LatchExchange.lag(next_target, changed)
        assigned = current_lag if conditional_delays else delay
        mass = .5 * (1. - SWITCH if target == next_target else SWITCH)
        for (_, first, second, command), frequency in readings(-current_lag, 1-next_lag, -assigned,
                                                               actions, marginal, initial).items():
            law[4 * target + first, command][4 * next_target + second] += mass * frequency
    log_score, accurate = 0., 0.
    assert abs(sum(spectrum.sum() for spectrum in law.values()) - 1.) < 1e-12
    for spectrum in law.values():
        total = spectrum.sum()
        log_score += sum(probability * log(probability / total) for probability in spectrum if probability > 0.)
        accurate += float(max(spectrum))
    return log_score, accurate


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    rows = []
    for changed in (False, True):
        for delay in range(5):
            score, correct = outcome(delay, changed)
            rows.append(dict(changed=changed, delay=delay, log_score=score, modal_accuracy=correct))
        score, correct = outcome(0, changed, conditional_delays=True)
        rows.append(dict(changed=changed, delay='target_conditioned', log_score=score, modal_accuracy=correct))
    write_csv(args.output, rows)
