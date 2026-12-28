"""Measure how often a censored service log identifies an irreversible objective."""

import argparse
from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import ceil, log, log1p
from pathlib import Path

from confirmatory.study import write_csv


LAWS = {
    'stationary': (0, Fraction(8, 100), Fraction(0)),
    'censored': (0, Fraction(22, 100), Fraction(0)),
    'delayed': (1, Fraction(8, 100), Fraction(45, 100)),
    'censored_and_delayed': (1, Fraction(22, 100), Fraction(45, 100)),
}
EARLIEST_START, LATEST_START, SHORTEST_LIFE = 4, 8, 12
STARTS = tuple(product(range(EARLIEST_START, LATEST_START + 1), repeat=2))
LAST_CERTAIN = EARLIEST_START + SHORTEST_LIFE - 1


def after_poll(due, waiting, positive, late, censored):
    yield (due, waiting), censored
    yield (positive if due is None else due, waiting), (1 - censored) * (1 - late)
    yield (due, positive if waiting is None else waiting), (1 - censored) * late


def replies(starts, censored, late):
    states = {(False, None, None): Fraction(1)}
    values = {}
    for tick in range(1, LAST_CERTAIN + 1):
        next_states = defaultdict(Fraction)
        values[tick] = Fraction(0)
        for (seen, arriving, waiting), probability in states.items():
            seen = seen or arriving is True
            if seen:
                values[tick] += probability
            next_states[seen, waiting, None] += probability / 3
            for opening in starts:
                for queues, probability_of_reply in after_poll(waiting, None, tick >= opening, late, censored):
                    if probability_of_reply:
                        next_states[seen, *queues] += probability * probability_of_reply / 3
        states = next_states
    return values


def information(regime, shift, censored, late):
    first = LATEST_START + shift
    by_start = [replies((left, right + shift), censored, late) for left, right in STARTS]
    positive = {t: sum(s[t] for s in by_start) / len(by_start) for t in range(first, LAST_CERTAIN + 1)}
    timed = {t: Fraction(3, 4) ** (t - 1) * positive[t] / 4 for t in positive}
    blind = sum(timed.values())
    scheduled = positive[LAST_CERTAIN]
    maximum_reply_time = 2 if late else 1
    guaranteed = LAST_CERTAIN - maximum_reply_time - first + 1
    last_possible = censored + (1 - censored) * late if late else Fraction(1)
    directed = 1 - censored ** guaranteed * last_possible
    controls = {'uniform': blind, 'fixed_late_commit': scheduled, 'poll_then_commit': directed}
    return [dict(regime=regime, logger=logger, first_certain=first, last_certain=LAST_CERTAIN,
                 witness_probability=float(p), exact_numerator=p.numerator, exact_denominator=p.denominator,
                 logs_for_95=ceil(log(.05) / log1p(-float(p))) if 0 < p < 1 else (1 if p else None))
            for logger, p in controls.items()]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, [row for regime, args in LAWS.items() for row in information(regime, *args)])
