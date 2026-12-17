"""Check whether randomized commands change public replies before exploring reachability."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import protected_frontier_scout_development as previous
from wide_transfer.panel import REGIMES


DRAWS = range(2310800, 2310812)
PILOT, SHUFFLES = 8, 255
ALPHA, MIN_DIFFERENCE = .01, .10
SELECTED = 'checked_reply_dependence'
CLOCKS = 8, 24, 96


def reply_test(histories, commands, seed):
    labels = {command: index for index, command in enumerate(commands)}
    allocations, outcomes = [], []
    for words, actions, _ in histories:
        if len(words) != len(actions)+1 or any(action not in labels for action in actions[:-1]):
            raise ValueError('the randomized evidence requires complete action and observation prefixes')
        readings = tuple(map(previous.unwrap, words[:-1]))
        outcomes.extend(first != second for first, second in zip(readings[:-1], readings[1:], strict=True))
        allocations.append(np.asarray([labels[action] for action in actions[:-1]]))
    outcomes = np.asarray(outcomes, dtype=float)
    counts = np.bincount(np.concatenate(allocations), minlength=len(commands))
    if np.any(counts == 0):
        return 0., 1.

    def statistic(assignment):
        changed = np.bincount(assignment, weights=outcomes, minlength=len(commands))/counts
        return float(np.ptp(changed))

    observed = statistic(np.concatenate(allocations))
    random = np.random.default_rng(seed)
    coincident = sum(statistic(np.concatenate([random.permutation(path) for path in allocations]))
                     >= observed - 1e-12 for _ in range(SHUFFLES))
    return observed, (1+coincident)/(1+SHUFFLES)


def probe(family, law, stream, seed, count, method):
    def collect(trials, capability):
        fallback = trials.world.interface.fallback
        commands = tuple(sorted(set(capability.allowed_commands) - {fallback}))
        logger = previous.live.DeadlineController(method(commands, fallback, seed))
        return commands, previous.live.histories(trials.gather(logger, count, 'checked_reply_discovery'))

    (commands, sample), charge = previous.evidence.protected(previous.panel, family, law, stream, count, collect)
    return commands, sample, charge


def compare(case):
    family, law, draw = case
    seed = f'disclosed-checked-command-effect:{family}:{law}:{draw}'
    commands, pilot, pilot_charge = probe(family, law, f'{seed}:pilot', f'{seed}:uniform', PILOT, previous.uniform)
    test_seed = int.from_bytes(seed.encode(), 'big')
    difference, tail = reply_test(pilot, commands, test_seed)
    selected = previous.ARMS[int(tail <= ALPHA and difference >= MIN_DIFFERENCE)]
    floor = previous.panel.FAMILIES[family].baseline
    rows = []
    prior_charges = None
    for arm, method in zip(previous.ARMS, (previous.scouts.Repeated, previous.ReachableUntried), strict=True):
        checked, continuation, charge = probe(family, law, f'{seed}:continue', f'{seed}:commands',
                                               CLOCKS[-1]-PILOT, method)
        if checked != commands:
            raise ValueError('the command-effect screen and subsequent discovery require the same protected commands')
        sample = [*pilot, *continuation]
        charges = [len(actions)+1 for _, actions, _ in sample]
        if sum(charges) != charge+pilot_charge or (prior_charges is not None and prior_charges != charges):
            raise ValueError('clock comparisons require equal and complete protected interaction charges')
        prior_charges = charges
        returns = [value > floor for _, _, value in sample]
        stages = [previous.milestones(history, law) for history in sample] if family == previous.RETRIEVAL else []
        for count in CLOCKS:
            row = dict(family=family, law=law, draw=draw, arm=arm, resets=count, charge=sum(charges[:count]),
                       selected=selected, change_difference=difference, permutation_tail=tail,
                       pilot_positive=sum(returns[:PILOT]), positive=sum(returns[:count]),
                       discovered=any(returns[:count]), postpilot_positive=sum(returns[PILOT:count]),
                       postpilot_discovered=any(returns[PILOT:count]))
            if stages:
                for label, values in zip(('key', 'door', 'drop'), zip(*stages[:count], strict=True), strict=True):
                    row[label] = sum(values)
            rows.append(row)
            if arm == selected:
                rows.append(dict(row, arm=SELECTED))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    roster = product(previous.panel.NOMINATIONS, sorted(REGIMES), DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(compare, roster) for row in group])
