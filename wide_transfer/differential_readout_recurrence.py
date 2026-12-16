"""Upper-bound a fixed-law readout group's chance of passing token recurrence."""

import argparse
from collections import defaultdict
from fractions import Fraction
from functools import cache
from itertools import combinations
from math import comb
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.acquired_event_feedback import ANCHOR_RESETS, MIN_NOVEL_VISITS
from wide_transfer.cyclic_archive_external_tasks import DifferentialLeakIsolation


@cache
def jointly_recurrent(first, second, lots, resets, minimum):
    neither = (1-first-second)**lots
    first_only = (1-second)**lots-neither
    second_only = (1-first)**lots-neither
    both = 1-neither-first_only-second_only
    step = ((0, 0, neither), (1, 0, first_only), (0, 1, second_only), (1, 1, both))
    distribution = {(0, 0): Fraction(1)}
    for _ in range(resets):
        updated = defaultdict(Fraction)
        for (first_count, second_count), probability in distribution.items():
            for a, b, chance in step:
                counts = min(minimum, first_count+a), min(minimum, second_count+b)
                updated[counts] += probability*chance
        distribution = updated
    return distribution.get((minimum, minimum), Fraction(0))**2


def report(output):
    lots = DifferentialLeakIsolation.jobs
    probabilities = {'calibration': (Fraction(1, 7),)*7,
                     'response': (Fraction(1, 7),)*5+(Fraction(1, 14),)*4}
    rows = []
    for anchor in (ANCHOR_RESETS, 24, 32, 48):
        resets = anchor//2
        for role, masses in probabilities.items():
            episode_probability = 1-(1-max(masses))**lots
            highest = sum(comb(resets, count)*episode_probability**count*(1-episode_probability)**(resets-count)
                          for count in range(MIN_NOVEL_VISITS, resets+1))**2
            upper = min(1, sum(jointly_recurrent(first, second, lots, resets, MIN_NOVEL_VISITS)
                               for first, second in combinations(masses, 2)))
            rows.append(dict(role=role, anchor_resets=anchor, fold_resets=resets, lots_per_reset=lots,
                             minimum_resets_per_label=MIN_NOVEL_VISITS, labels=len(masses),
                             best_label_two_fold_pass=float(highest), any_pair_upper=float(upper)))
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)
