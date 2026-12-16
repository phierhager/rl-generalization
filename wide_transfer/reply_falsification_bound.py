"""Translate power of a protected reply test into a bound on a gain-reversing law."""

import argparse
from itertools import product
from math import ceil, log, log1p
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.study import upper_binomial


def harm_bound(positives, episodes, sensitivity, tail):
    if not 0 <= sensitivity <= 1 or not 0 < tail < 1 or not 0 <= positives <= episodes or episodes <= 0:
        raise ValueError('use bounded test power, a one-sided tail and an independent episode count')
    return min(1., upper_binomial(positives, episodes, tail) / sensitivity) if sensitivity else 1.


def minimum_episodes(sensitivity, risk, tail):
    if not 0 <= sensitivity <= 1 or not 0 < risk < 1 or not 0 < tail < 1:
        raise ValueError('use probabilities in their supported intervals')
    return ceil(log(tail) / log1p(-risk * sensitivity)) if sensitivity else None


def cells():
    risk = .05
    for sensitivity, tail, episodes in product((0., .25, .50, .90, 1.), (.05, .00005), (12, 36, 59, 66, 128, 512)):
        necessary = minimum_episodes(sensitivity, risk, tail)
        if necessary is not None:
            if harm_bound(0, necessary, sensitivity, tail) > risk + 1e-12:
                raise ValueError('the returned episode count must clear the bound')
            if harm_bound(0, necessary - 1, sensitivity, tail) <= risk:
                raise ValueError('the returned count must be minimal')
        upper = harm_bound(0, episodes, sensitivity, tail)
        yield dict(sensitivity=sensitivity, tail=tail, episodes=episodes, maximum_harm=upper,
                   required_episodes=necessary, gate_pass=upper <= risk)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(cells()))
