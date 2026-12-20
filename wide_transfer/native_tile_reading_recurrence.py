"""Calculate recurrence of exact native tile histories and canonical initial boards."""

import argparse
from collections import defaultdict
from math import comb, isclose
from pathlib import Path

from scipy.stats import binom

from confirmatory.study import write_csv
from wide_transfer.live_replicated_scope_transfer_external_tasks import NativeTileMerge, tile_game


def initial_probabilities():
    root = tile_game().new_initial_state()
    histories, boards = [], defaultdict(float)
    for first, mass in root.chance_outcomes():
        first_state = root.child(first)
        for second, likelihood in first_state.chance_outcomes():
            board = str(first_state.child(second))
            probability = mass * likelihood
            histories.append(probability)
            boards[board] += probability
    if len(histories) != 960 or len(boards) != 480 or not isclose(sum(histories), 1., abs_tol=1.e-12):
        raise ValueError('require the native two-spawn starting distribution')
    return histories, tuple(boards.values())


def expected_recurring(probabilities, half):
    games = NativeTileMerge.games
    return sum(binom.sf(1, half, 1. - (1. - probability)**games)**2 for probability in probabilities)


def rows():
    histories, boards = initial_probabilities()
    games = NativeTileMerge.games
    for episodes in (48, 96):
        half = episodes // 2
        for coding, states in (('ordered_history', histories), ('canonical_board', boards)):
            yield dict(episodes=episodes, opportunity=1, representation=coding, support_size=len(states),
                       recurring_expected=expected_recurring(states, half), bound_type='exact expectation')
        largest = max(histories)
        for opportunity in range(2, NativeTileMerge.turns + 1):
            # A move can merge tiles. Before this spawn there are no more
            # than opportunity tiles on the board, and more open cells
            # can only lower the probability of a fixed spawn action.
            largest *= .9 / (16 - opportunity)
            bound = comb(half, 2)**2 * (games * largest)**3 * games
            yield dict(episodes=episodes, opportunity=opportunity, representation='ordered_history', support_size=None,
                       recurring_expected=bound, bound_type='upper bound')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(rows()))
