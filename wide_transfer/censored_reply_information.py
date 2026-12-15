"""Compute evidence equivalence and decision limits for a disclosed service request."""

import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv


LABELS = (0, 1, 2), (1, 0, 2)
DROP = Fraction(1, 250)
FORMATS = 'receipt_symbol', 'arrival_history'
SCHEDULES = {
    'early_cutoff': ((0, 2),),
    'one_completed_window': ((0, 5),),
    'three_completed_same_source': ((0, 5),) * 3,
    'two_completed_different_sources': ((0, 5), (1, 5)),
}


def readings(hidden, source, observed_until, format_):
    possible_age = (1, 3, 8)[(hidden + source) % 3]
    result = defaultdict(Fraction)
    result[0] = DROP
    for jitter in (0, 1):
        age = possible_age + jitter
        visible = age <= min(observed_until, 5)
        code = ((age if format_ == 'arrival_history' else 1) if visible else 0)
        result[code] += (1 - DROP) / 2
    return result


def decisions(schedule, format_, labels):
    signals = defaultdict(lambda: [Fraction(), Fraction(), Fraction()])
    for hidden, target in enumerate(labels):
        observations = tuple(readings(hidden, source, limit, format_).items() for source, limit in schedule)
        for combination in product(*observations):
            observed, likelihoods = zip(*combination, strict=True)
            probability = Fraction(1, 3)
            for likelihood in likelihoods:
                probability *= likelihood
            signals[observed][target] += probability
    return dict(signals)


def episode_logs(signals, logger):
    log = defaultdict(Fraction)
    for record, label_mass in signals.items():
        if logger == 'reference_only':
            log[record, 'reference', 'reference_return'] += sum(label_mass)
            continue
        for target, mass in enumerate(label_mass):
            for action in range(3):
                log[record, action, action == target] += mass / 3
    return log


def total_variation(first, second):
    return sum(abs(first[key] - second[key]) for key in first.keys() | second.keys()) / 2


def best_accuracy(signals):
    return sum(max(masses) for masses in signals.values())


def known_policy_cross_accuracy(signals, altered):
    matches = Fraction()
    for record, masses in signals.items():
        actions = [action for action, mass in enumerate(masses) if mass == max(masses)]
        matches += sum(altered[record][action] for action in actions) / len(actions)
    return matches


def analyze():
    outcomes = []
    for name, schedule in SCHEDULES.items():
        timed, swapped = (decisions(schedule, 'arrival_history', labels) for labels in LABELS)
        compatible = {record: [(a + b) / 2 for a, b in zip(masses, swapped[record], strict=True)]
                      for record, masses in timed.items()}
        for format_, logger in product(FORMATS, ('reference_only', 'uniform_terminal_actions')):
            usual, different = (decisions(schedule, format_, labels) for labels in LABELS)
            distance = total_variation(episode_logs(usual, logger), episode_logs(different, logger))
            outcomes.append(dict(schedule=name, format=format_, logger=logger, probes=len(schedule),
                                 log_total_variation=str(distance),
                                 same_format_known_law_accuracy=str(best_accuracy(usual)),
                                 timed_known_law_accuracy=str(best_accuracy(timed)),
                                 timed_accuracy_under_hidden_swap=str(known_policy_cross_accuracy(timed, swapped)),
                                 ambiguous_pair_maximin_timed=str(best_accuracy(compatible))))
    return outcomes


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    write_csv(cli.parse_args().output, analyze())
