"""Isolate planning depth with one clock-dependent return and transition fit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import clock_dependent_return_development as clock
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import REGIMES
from wide_transfer.scope_monitor_tasks import KEEP, SECURE


FIT, CHECK = 20, 8
feedback = clock.feedback
design = clock.disclosed


def forecast(spec, counts, time_weights):
    words = {word: index for index, word in enumerate(spec.words)}
    dimensions = len(words), len(spec.commands)
    transitions = np.zeros((*dimensions, len(words)))
    terms = np.empty((*dimensions, 3), dtype=int)
    for word, index in words.items():
        for column, command in enumerate(spec.commands):
            terms[index, column] = spec.terms[word, command]
            row = counts.get((word, command), {word: 1})
            for target, mass in row.items():
                transitions[index, column, words[target]] = mass / sum(row.values())
    return words, transitions, time_weights[:, terms].sum(axis=-1)


def supplied_kernel(family, law, commands, words):
    """Give the planner the real compact-state transitions for attribution only."""
    task = design.TASKS[family]
    recoded = law == 'observation'
    inverse = pow(task.scale, -1, task.modulus)
    result = np.zeros((len(words), len(commands), len(words)))
    for word, row in words.items():
        decoded = (word - task.offset) * inverse % task.modulus if recoded else word
        group, state = divmod(decoded, 4)
        for col, command in enumerate(commands):
            actual = DRIVE[command == SECURE] if law == 'actions' and command in DRIVE else command
            if family == design.tasks.MODES:
                routes = ((4 * group + task.set_relay(state, actual), 1.),)
            else:
                first, second = task.apply(divmod(state, 2), actual, law == 'dynamics')
                routes = ((4 * (group ^ target_flip) + 2 * first + (second ^ register_flip), arrival * slip)
                          for (target_flip, arrival), (register_flip, slip)
                          in product(((0, .996), (1, .004)), ((0, .9991), (1, .0009))))
            for following, weight in routes:
                observed = (task.scale * following + task.offset) % task.modulus if recoded else following
                if observed not in words:
                    return None
                result[row, col, words[observed]] += weight
    return result


def planning_tables(transition, credits):
    horizon, words, _ = credits.shape
    values = np.zeros((horizon + 1, words))
    for depth in range(1, horizon + 1):
        action_values = credits + np.einsum('sab,tb->tsa', transition, values[1:])
        values[:-1] = action_values.max(axis=2)
        if depth in (1, 4, 16, horizon):
            yield depth, action_values.argmax(axis=2)


def model_gain(policy, transition, credits, initial, offset):
    distribution = initial.copy()
    total = 0.
    for age, choices in enumerate(policy):
        states = np.arange(len(distribution))
        total += distribution @ credits[age, states, choices]
        distribution = distribution @ transition[states, choices]
    return float(total / len(policy) + offset)


def offset(learning, words, delay, spec, credits):
    action_indices = {action: i for i, action in enumerate(spec.commands)}
    residual = []
    for path, commands, observed in learning:
        predicted = 0.
        for age, action in enumerate(commands):
            state = feedback.current_state(path[age], commands[max(0, age - delay):age], spec.dynamics)
            if state in words and action in action_indices:
                predicted += credits[age, words[state], action_indices[action]]
        residual.append(observed - predicted / len(credits))
    return mean(residual)


class Lookahead(clock.ClockActor):
    def __init__(self, fallback, delay, spec, words, table):
        feedback.Actor.__init__(self, fallback, delay, {}, spec.dynamics)
        self.spec, self.words, self.plan = spec, words, table

    def action(self, history, remaining, abort=False):
        if abort:
            return self.fallback
        state, age = history
        word = feedback.current_state(*state, self.transitions)
        if word not in self.words:
            return KEEP
        return self.spec.commands[self.plan[age, self.words[word]]]


def compare(identity, *, exact_substitute=False):
    family, law, draw = identity
    seed = f'disclosed-clock-return-lookahead:{family}:{draw}'
    episodes, commands, charge, scope = feedback.gather(
        design, family, law, f'{seed}:fitting', FIT + CHECK,
        lambda available, fallback: feedback.Uniform(available, fallback, f'{seed}:fitting'))
    if len(episodes) != FIT + CHECK:
        raise ValueError('use the full shared protected fit')
    learning, checking = episodes[:FIT], episodes[FIT:]
    labels = {word for path, _, _ in learning for word in path}
    tables = [feedback.transition_map(feedback.transition_rows(learning, delay), 8) for delay in feedback.DELAYS]
    checked = [feedback.predict_score(feedback.transition_rows(checking, delay), transition, len(labels))
               for delay, transition in zip(feedback.DELAYS, tables, strict=True)]
    delay = max(feedback.DELAYS, key=checked.__getitem__)
    counts = tables[delay]
    spec = clock.reward.ReturnDesign(commands, {key: feedback.modal(value) for key, value in counts.items()})
    horizon = max(len(pressed) for _, pressed, _ in learning)
    basis = clock.temporal_features(horizon)['clock_harmonics']
    words, transition, credits = forecast(spec, counts, basis @ clock.fit(learning, spec, delay, basis))
    initial = np.zeros(len(words))
    for path, _, _ in learning:
        initial[words[path[0]]] += 1. / len(learning)
    intercept = offset(learning, words, delay, spec, credits)
    kernels = {'learned': transition}
    if exact_substitute:
        kernels['supplied'] = supplied_kernel(family, law, commands, words)
    for kernel, dynamics in kernels.items():
        if dynamics is None:
            raise ValueError('the disclosed compact representation must cover each true successor')
        for depth, table in planning_tables(dynamics, credits):
            def assess(_commands, fallback):
                return Lookahead(fallback, delay, spec, words, table)

            tested, _, _, failed = feedback.gather(design, family, law, f'{seed}:assessment', feedback.ASSESS, assess)
            if len(tested) != feedback.ASSESS:
                raise ValueError('finish all independent protected assessments')
            predicted = model_gain(table, dynamics, credits, initial, intercept)
            gain = mean(value for _, _, value in tested)
            row = dict(family=family, law=law, draw=draw, depth=depth, delay=delay, fitting_charge=charge,
                       predictive_accuracy=checked[delay][1], nominal_gain=predicted, assessed_gain=gain,
                       optimism=predicted - gain, scope_failure=scope or failed)
            yield dict(row, kernel=kernel) if exact_substitute else row


def evaluate(identity, *, exact_substitute=False):
    return list(compare(identity, exact_substitute=exact_substitute))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=12)
    cli.add_argument('--exact-transition-substitute', action='store_true')
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    roster = product(clock.FAMILIES, REGIMES, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        runner = partial(evaluate, exact_substitute=args.exact_transition_substitute)
        write_csv(args.output, [row for group in pool.map(runner, roster) for row in group])
