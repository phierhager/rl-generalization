"""Predict complete-program fit quality in a disclosed fixed-law decision schedule."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import evidence_priority_transfer_external_tasks as prior
from wide_transfer import joint_reply_transfer_external_tasks as current


TASKS = {
    prior.NATIVE: prior.NativeDieRace, prior.FLIGHT: prior.VariableMassFlight, prior.PACKETS: prior.TASKS[prior.PACKETS],
    current.NATIVE: current.ShogiRedeployment, current.ROTATION: current.ReactionWheelAttitude,
    current.EXPRESSION: current.ExpressionTree,
}
FIT_COUNTS = 24, 48, 96, 192


def terminal_values(task, profile, altered, alternate):
    initial = task.initial(profile)

    def expand(state, index):
        if index == len(task.offers):
            yield task.terminal(profile, state, alternate)
            return
        for action in range(len(prior.COMMANDS)):
            next_state = task.transition(profile, index, state, action, altered)
            yield from expand(next_state, index + 1)

    values = tuple(expand(initial, 0))
    low, high = min(values), max(values)
    if high <= low:
        raise ValueError('the disclosed profile has no discriminating terminal gain')
    return tuple((value - low) / (high - low) for value in values)


def curve(values, p_profile, trials):
    totals = Counter(values)
    eligible = len(values)
    area = previous = 0.
    for value, count in sorted(totals.items()):
        reach = 1. - (1. - p_profile * eligible / len(values)) ** trials
        area += (value - previous) * reach
        eligible -= count
        previous = value
    return area


def describe(family, task, law):
    profiles = [terminal_values(task, profile, law == 'dynamics', law == 'objective') for profile in task.profile_support]
    p_profile = 1. / len(profiles)
    for trials in FIT_COUNTS:
        coverage = {f'probability_replay_{n}': mean(1. - (1. - p_profile * sum(value >= n / 100 for value in group)
                                                          / len(group)) ** trials for group in profiles)
                    for n in (80, 90)}
        density = {f'program_density_{n}': mean(sum(value >= n / 100 for value in group) / len(group)
                                              for group in profiles) for n in (80, 90)}
        yield dict(family=family, law=law, fit_trials=trials, expected_gain=mean(curve(group, p_profile, trials) for group in profiles),
                   mean_random_gain=mean(map(mean, profiles)), **coverage, **density)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    settings = cli.parse_args()
    write_csv(settings.output, [row for family, law in product(TASKS, ('stationary', 'objective', 'dynamics'))
                                for row in describe(family, TASKS[family], law)])
