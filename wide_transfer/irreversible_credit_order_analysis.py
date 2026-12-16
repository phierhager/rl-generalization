"""Measure how much exact low-order credit explains in disclosed irreversible tasks."""

import argparse
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import live_numeric_transition_pressure_external_tasks as disclosed


CASES = ((disclosed.FILTER, 'stationary'), (disclosed.FILTER, 'objective'),
         (disclosed.SOLITAIRE, 'stationary'), (disclosed.SOLITAIRE, 'actions'))


def interactions(values):
    """Decompose a payoff tensor under independent uniform choices at each step."""
    axes = tuple(range(values.ndim))
    effects = {}
    for order in range(values.ndim + 1):
        for members in combinations(axes, order):
            marginal = values.mean(axis=tuple(i for i in axes if i not in members), keepdims=True)
            effects[members] = marginal - sum(effect for subset, effect in effects.items()
                                              if all(axis in members for axis in subset))
    if not np.allclose(sum(effects.values()), values):
        raise ValueError('the complete action interactions must recover the original payoff table')
    return effects


def summarize(family, law):
    task = disclosed.TASKS[family]
    programs = disclosed.PROGRAMS
    arity, steps = len(disclosed.COMMANDS), len(programs[0])
    payoffs = []
    for profile in range(task.profile_count):
        values = task.payouts(profile, law)
        payoffs.append(np.asarray([values[program] for program in programs]).reshape((arity,) * steps))
    blind_program = int(np.argmax(np.mean(payoffs, axis=0)))
    rows = []
    for profile, values in enumerate(payoffs):
        components = interactions(values)
        norm = [sum(float(np.mean(effect**2)) for subset, effect in components.items() if len(subset) == order)
                for order in range(1, steps + 1)]
        variance = float(np.var(values))
        if not np.isclose(sum(norm), variance):
            raise ValueError('orthogonal action effects must partition the uniform payoff variance')
        prediction = components[()]
        for order in range(1, steps + 1):
            prediction = prediction + sum(effect for subset, effect in components.items() if len(subset) == order)
            chosen = int(np.argmax(np.round(prediction, 13)))
            rows.append(dict(family=family, law=law, profile=profile, order=order,
                             oracle=float(values.max()), uniform=float(values.mean()),
                             blind=float(values.flat[blind_program]), projected=float(values.flat[chosen]),
                             variance=variance, cumulative_variance=sum(norm[:order]),
                             high_programs=int(np.count_nonzero(values >= .8))))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [row for family, law in CASES for row in summarize(family, law)]
    for family, law in CASES:
        values = [row for row in rows if (row['family'], row['law']) == (family, law)]
        print(family, law, *[round(mean(row['projected'] for row in values if row['order'] == order), 4)
                              for order in range(1, 5)], round(mean(row['blind'] for row in values), 4))
    write_csv(args.output, rows)
