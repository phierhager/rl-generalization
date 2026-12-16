"""Compare sequential rank evidence with fixed reference-block monitoring."""

import argparse
from bisect import insort, bisect_right
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import permutations, product
from math import factorial, isclose, log
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.offline_restart_probe_monitor import RestartingEvidence
from wide_transfer.paired_gain_watch import PairedGainWatch
from wide_transfer.study import upper_binomial


HORIZON, TAIL, DRAWS = 96, .01, 4096
CALIBRATION, BLOCK, LOOKS, MARGIN = 16, 6, 128, .05
POWERS = 1, 4, 12
ARMS = 'registered_block', 'finite_horizon_block', 'sequential_ordinal'


@cache
def denominators(size):
    return tuple(sum(rank**power for rank in range(1, size + 1)) for power in POWERS)


def ordinal_factor(rank, size):
    return mean(size * (size - rank + 1)**power / divisor
                for power, divisor in zip(POWERS, denominators(size), strict=True))


class OrdinalWatch:
    def __init__(self, seed, alpha):
        self.random = Random(seed)
        self.observed = []
        self.process = RestartingEvidence(alpha)

    def observe(self, candidate, reference=0.):
        observation = candidate - reference, self.random.random()
        rank = 1 + bisect_right(self.observed, observation)
        insort(self.observed, observation)
        self.process.observe(log(ordinal_factor(rank, len(self.observed))))
        return self.process.alarm is not None


def fixture():
    """Every no-tie ordering has one insertion-rank path and unit factor means."""
    for size in range(1, 7):
        words = {tuple(1 + sum(sequence[i] < number for i in range(index)) for index, number in enumerate(sequence))
                 for sequence in permutations(range(size))}
        if len(words) != factorial(size) or not isclose(mean(ordinal_factor(rank, size) for rank in range(1, size + 1)), 1.):
            raise ValueError('the monitor must use uniform sequential ranks under exchangeability')


def sample(rng, shape, change, strength):
    for time in range(1, HORIZON + 1):
        switched = change is not None and time > change
        if shape == 'binary':
            yield float(rng.random() < (.72 - strength if switched else .72))
        else:
            width = .26 if switched and shape == 'variance_only' else .13
            center = .65 - strength * switched
            yield center + rng.uniform(-width, width)


def alarms(values, seed, *, horizon=HORIZON, margin=MARGIN):
    monitoring = (PairedGainWatch(seed, CALIBRATION, BLOCK, margin, TAIL, LOOKS),
                  PairedGainWatch(seed, CALIBRATION, BLOCK, margin, TAIL, (horizon - CALIBRATION) // BLOCK),
                  OrdinalWatch(seed, TAIL))
    alarms_at = [None, None, None]
    for index, value in enumerate(values, 1):
        for number, watcher in enumerate(monitoring):
            if alarms_at[number] is None and watcher.observe(value, 0.):
                alarms_at[number] = index
    return alarms_at


def evaluate(case):
    shape, change, strength = case
    collected = [[] for _ in ARMS]
    for draw in range(DRAWS):
        seed = f'ordinal-gain-monitor:{shape}:{change}:{strength}:{draw}'
        values = sample(Random(seed), shape, change, strength)
        for receipts, alarm in zip(collected, alarms(values, f'{seed}:ties'), strict=True):
            receipts.append(alarm)
    for name, receipts in zip(ARMS, collected, strict=True):
        early = sum(value is not None and (change is None or value <= change) for value in receipts)
        late = [value - change for value in receipts if value is not None and change is not None and value > change]
        yield dict(shape=shape, change=change, drop=strength, draws=DRAWS, arm=name,
                   before_or_stationary_alarm=early, alarm_upper=upper_binomial(early, DRAWS, .05),
                   within_8=sum(delay <= 8 for delay in late), within_16=sum(delay <= 16 for delay in late),
                   within_32=sum(delay <= 32 for delay in late), eventual=len(late),
                   mean_detected_delay=mean(late) if late else None)


def run(case):
    return list(evaluate(case))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    fixture()
    cases = [(shape, None, 0.) for shape in ('uniform', 'binary')]
    cases.extend(product(('uniform', 'binary'), (6, 16, 32, 64), (.10, .22)))
    cases.extend(('variance_only', change, 0.) for change in (6, 16, 32, 64))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(run, cases) for row in group])
