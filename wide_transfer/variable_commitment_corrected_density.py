"""Forecast the available gain of complete-program replay with the corrected payout."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import commitment_slot_return_density as fixed
from wide_transfer import program_archive_locality_development as programs
from wide_transfer import variable_commitment_payoff_correction as design


LAWS, BUDGETS = ('stationary', 'objective', 'dynamics'), (48, 96, 192)


def distribution(task, profile, altered, alternate):
    def routes(state, position):
        left = task.length(profile) - position
        if not left or task.finished(profile, state):
            yield task.terminal(profile, state, alternate), 3**left
        else:
            for action in range(3):
                child = task.transition(profile, position, state, action, altered)
                yield from routes(child, position + 1)

    counts = Counter()
    for outcome, multiplicity in routes(task.initial(profile), 0):
        counts[outcome] += multiplicity
    if counts.total() != 3**task.length(profile):
        raise ValueError('every uniform program requires exactly one terminal outcome')
    low, high = min(counts), max(counts)
    if high <= low:
        raise ValueError('verify a nondegenerate normalized terminal payoff')
    return tuple((score - low) / (high - low) for score, n in counts.items() for _ in range(n))


def forecast():
    for family, law in product(design.NOMINATIONS, LAWS):
        task = design.TASKS[family]
        profiles = [distribution(task, p, law == 'dynamics', law == 'objective') for p in task.profile_support]
        for fits in BUDGETS:
            yield dict(family=family, law=law, fit_resets=fits, random_gain=mean(map(mean, profiles)),
                       expected_gain=mean(fixed.curve(values, 1. / len(profiles), fits) for values in profiles),
                       density_80=mean(sum(x >= .8 for x in values) / len(values) for values in profiles))


def compare(identity):
    family, law, draw, fits = identity
    seed = f'disclosed-corrected-program-density:{family}:{law}:{draw}'
    world = design.Episodes(family, law, 0, f'{seed}:discovery')
    try:
        ref = design.reference(world)
        with patch.object(world, 'discovery_scope', True):
            trials = programs.slot.trials(world, programs.events.PASSIVE + fits)
            maximum, commands = programs.setup(trials, world, ref)
            fit, complete = (programs.events.variable_programs(trials, ref, maximum, commands, seed, fits)
                             if maximum else ({}, 0))
        spent, loss = world.spent, not trials.clean
    finally:
        world.close()
    gain, assessment_loss = programs.assess(design, family, law, f'{seed}:assessment', fit, maximum)
    return dict(family=family, law=law, draw=draw, fit_resets=fits, gain=gain, complete=complete,
                contexts=len(fit), charged=spent, scope_failure=loss or assessment_loss)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', required=True, type=int)
    cli.add_argument('--draws', default=16, type=int)
    cli.add_argument('--forecast', required=True, type=Path)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    write_csv(args.forecast, list(forecast()))
    cases = product(design.NOMINATIONS, LAWS, range(args.first_draw, args.first_draw + args.draws), BUDGETS[:2])
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, list(pool.map(compare, cases)))
