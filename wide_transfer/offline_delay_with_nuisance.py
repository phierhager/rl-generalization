"""Determine how much immediate-action evidence remains after accounting for delayed effects."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.offline_delay_excitation import DRIVE, HORIZONS, NOISE, operating_point


ORDER = (1, 2, 4)
RANDOM_SEQUENCE_COUNT = 1024


def complete_cycle(history):
    nodes = {state: [-1., 1.] for state in product((-1., 1.), repeat=history)}
    stack = [(-1.,) * history]
    walk = []
    while stack:
        state = stack[-1]
        if nodes[state]:
            stack.append((*state[1:], nodes[state].pop()))
        else:
            walk.append(stack.pop()[-1])
    commands = tuple(reversed(walk[:-1]))
    observed = {tuple(commands[(index + offset) % len(commands)] for offset in range(history + 1))
                for index in range(len(commands))}
    if len(observed) != len(commands) or len(commands) != 2 ** (history + 1):
        raise ValueError('the command cycle must visit each possible full action history exactly once')
    return commands


def recorded(cycle, horizon, history):
    return np.asarray([cycle[index % len(cycle)] for index in range(-history, horizon)])


def residual_information(commands, horizon, history, trend):
    focus = commands[history:]
    predictors = [np.ones(horizon)]
    predictors.extend(commands[start:start + horizon] for start in range(history))
    if trend:
        predictors.append(np.linspace(-1., 1., horizon))
    nuisance = np.column_stack(predictors)
    coefficients, _, _, _ = np.linalg.lstsq(nuisance, focus, rcond=None)
    residual = focus - nuisance @ coefficients
    return float(residual @ residual)


def figures(horizon, history, trend, experiment, sequences):
    information = [residual_information(sequence, horizon, history, trend) for sequence in sequences]
    distance = [DRIVE * np.sqrt(value) / NOISE for value in information]
    power = [operating_point(value)[0] for value in distance]
    return dict(horizon=horizon, unknown_lags=history, unknown_time_trend=trend, experiment=experiment,
                command_sequences=len(information), information_fraction=mean(information) / horizon,
                gain_ceiling=.95 * mean(power), minimum_gain_ceiling=.95 * min(power))


def study():
    random = np.random.default_rng(97231)
    for horizon, history in product(HORIZONS, ORDER):
        cycle = complete_cycle(history)
        schedules = tuple(recorded(cycle[phase:] + cycle[:phase], horizon, history) for phase in range(len(cycle)))
        catalogue = {
            'constant': (recorded((1.,), horizon, history),),
            'alternating': (recorded((1., -1.), horizon, history),),
            'all_action_histories': (schedules[0],),
            'independent_commands': random.choice((-1., 1.), size=(RANDOM_SEQUENCE_COUNT, horizon + history)),
        }
        for trend in (False, True):
            balanced = max(schedules, key=lambda schedule: residual_information(schedule, horizon, history, trend))
            policies = {**catalogue, 'balanced_history_phase': (balanced,)}
            for experiment, sequences in policies.items():
                yield figures(horizon, history, trend, experiment, sequences)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(study()))
