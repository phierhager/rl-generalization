"""Identify reply decisions and an adverse conjunction from offline paths."""

import argparse
from collections import defaultdict
from fractions import Fraction
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import concurrent_fault_information_bound as known


NAMESPACE = 'disclosed-offline-concurrent-bindings'
PREFIXES = 0, 4, 8, 16, 32, 64, 128
LOGGERS = 'step_uniform', 'episode_mapping'
FEEDBACK = 'graded_count', 'completion_only'
HORIZON = known.ConcurrentFaults.cycles
TARGET = tuple(known.ConcurrentFaults.response(state, False) for state in known.STATES)
TABLES = np.asarray(tuple(product(known.COMMANDS, repeat=len(known.STATES))), dtype=np.int8)
SAFE = (known.WAIT,) * len(known.STATES)
STRESS_LOSS, HARM_CAP = Fraction(1, 4), Fraction(1, 20)


def exposure_step(streak, state, action):
    if streak >= 3:
        return streak
    return streak + 1 if state[0] == state[1] and action == 2 else 0


@cache
def state_transitions(state, action):
    return tuple(zip(known.STATES, known.outcome_probabilities(state, action, False), strict=True))


def logs(seed, logger):
    rng = Random(f'{seed}:reset-and-transition')
    decisions = Random(f'{seed}:commands')
    for _ in range(PREFIXES[-1]):
        states, commands, streak = [], [], 0
        state = rng.randrange(len(known.STATES))
        memory = tuple(decisions.choice(known.COMMANDS) for _ in known.STATES)
        for _ in range(HORIZON):
            choice = memory[state] if logger == 'episode_mapping' else decisions.choice(known.COMMANDS)
            states.append(state)
            commands.append(choice)
            streak = exposure_step(streak, known.STATES[state], choice)
            probabilities = tuple(weight for _, weight in state_transitions(known.STATES[state], choice))
            state = rng.choices(range(len(known.STATES)), weights=probabilities)[0]
        yield tuple(states), tuple(commands), streak >= 3


@cache
def nominal_and_stressed(mapping):
    mass = {(state, 0, 0): Fraction(1, 4) for state in known.STATES}
    indices = dict(zip(known.STATES, range(len(known.STATES)), strict=True))
    for _ in range(HORIZON):
        following = defaultdict(Fraction)
        for (state, correct, streak), weight in mass.items():
            index = indices[state]
            action = mapping[index]
            succeeded = correct + (action == TARGET[index])
            exposed = exposure_step(streak, state, action)
            for nxt, probability in state_transitions(state, action):
                following[nxt, succeeded, exposed] += weight * probability
        mass = following
    ordinary, stress, risk = 0, 0, 0
    for (_, correct, streak), weight in mass.items():
        reward = known.PER_CYCLE * correct + known.COMPLETION_BONUS * (correct == HORIZON)
        ordinary += weight * reward
        stress += weight * (-STRESS_LOSS if streak >= 3 else reward)
        risk += weight * (streak >= 3)
    return ordinary, stress, risk


def consensus(models):
    return tuple(int(values[0]) if np.all(values == values[0]) else known.WAIT for values in models.T)


def robust(mapping, stress_compatible):
    if not stress_compatible:
        return mapping, nominal_and_stressed(mapping)[0]
    proposals = []
    choices = tuple((known.WAIT, command) if command != known.WAIT else (known.WAIT,) for command in mapping)
    for restricted in product(*choices):
        _, stress, risk = nominal_and_stressed(restricted)
        if risk <= HARM_CAP:
            proposals.append((stress, restricted))
    gain, policy = max(proposals)
    return policy, gain


def witnessed_full_path(mapping, episodes):
    return any(all(mapping[state] == action for state, action in zip(states, actions, strict=True))
               for states, actions, _ in episodes)


def unknown_action_keys(mapping, episodes):
    observed = {(state, action) for states, actions, _ in episodes for state, action in zip(states, actions, strict=True)}
    return sum(action != known.WAIT and (state, action) not in observed for state, action in enumerate(mapping))


def measure(histories, feedback):
    survivor = np.ones(len(TABLES), dtype=bool)
    rows = []
    stressed_event_observed = False
    for count in range(PREFIXES[-1] + 1):
        if count:
            states, actions, trigger = histories[count - 1]
            true_hits = sum(TARGET[state] == action for state, action in zip(states, actions, strict=True))
            hits = (TABLES[:, states] == np.asarray(actions)).sum(axis=1)
            if feedback == 'completion_only':
                survivor &= (hits == HORIZON) == (true_hits == HORIZON)
            else:
                survivor &= hits == true_hits
            stressed_event_observed |= trigger
        if count in PREFIXES:
            compatible = TABLES[survivor]
            assert len(compatible)
            plan = consensus(compatible)
            checked, lower = robust(plan, not stressed_event_observed)
            nominal, _, risk = nominal_and_stressed(plan)
            exact_gain = nominal if len(compatible) == 1 else 0.
            eligible = any(command != known.WAIT for command in checked)
            rows.append(dict(logs=count, models=len(compatible), strict_gain=float(exact_gain),
                             consensus_gain=float(nominal), stress_possible=not stressed_event_observed,
                             nominal_excess_harm=not stressed_event_observed and risk > HARM_CAP,
                             robust_gain=float(nominal_and_stressed(checked)[0]), robust_lower=float(lower),
                             robust_deployed=eligible, robust_unlogged_keys=unknown_action_keys(checked, histories[:count]),
                             robust_unlogged_complete=eligible and not witnessed_full_path(checked, histories[:count])))
    return rows


def study(first, draws):
    for draw, logger in product(range(first, first + draws), LOGGERS):
        histories = tuple(logs(f'{NAMESPACE}:{draw}', logger))
        for feedback in FEEDBACK:
            for outcome in measure(histories, feedback):
                yield dict(draw=draw, logger=logger, feedback=feedback, **outcome)


def compact(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['logger'], row['feedback'], row['logs']].append(row)
    for (logger, feedback, count), cases in sorted(groups.items()):
        fields = {name: mean(case[name] for case in cases) for name in (
            'models', 'strict_gain', 'consensus_gain', 'stress_possible', 'nominal_excess_harm', 'robust_gain',
            'robust_lower', 'robust_deployed', 'robust_unlogged_keys', 'robust_unlogged_complete')}
        yield dict(logger=logger, feedback=feedback, logs=count, draws=len(cases), **fields)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=256)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--summary', type=Path)
    args = cli.parse_args()
    rows = list(study(args.first_draw, args.draws))
    write_csv(args.output, rows)
    if args.summary:
        write_csv(args.summary, list(compact(rows)))
