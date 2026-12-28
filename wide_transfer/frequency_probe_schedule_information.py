"""Compute the decision information of censored probes in a finite hidden oscillator."""

import argparse
from functools import cache
from itertools import product
from math import fsum
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.live_serial_readout_transfer_external_tasks import FrequencySwitching


TASK = FrequencySwitching
PHASES = TASK.cycle
SPEEDS = tuple(TASK.speed(mode, 'stationary') for mode in (0, 1))
INITIAL = (1 << (2 * PHASES)) - 1


def observed_high(time):
    mask = 0
    for mode, phase in product(range(2), range(PHASES)):
        if (phase + SPEEDS[mode] * time) % PHASES >= PHASES // 2:
            mask |= 1 << (mode * PHASES + phase)
    return mask


SLICES = tuple(observed_high(time) for time in range(PHASES))
SLOW, FAST = (1 << PHASES) - 1, INITIAL ^ ((1 << PHASES) - 1)


def legal_answer(mask):
    return max((mask & SLOW).bit_count(), (mask & FAST).bit_count())


@cache
def value(mask, time, last, budget, censor, rule):
    """Propagate correct-answer mass over deterministic phases and independent dropout."""
    if not mask or time > last or budget == 0:
        return legal_answer(mask)
    wait = value(mask, time + 1, last, budget, censor, rule) if rule != 'consecutive' else 0.
    if rule == 'even_only' and time % 2:
        return wait
    high = SLICES[time % PHASES]
    missing = value(mask, time + 1, last, budget - 1, censor, rule)
    positive = value(mask & high, time + 1, last, budget - 1, censor, rule)
    negative = value(mask & ~high, time + 1, last, budget - 1, censor, rule)
    observed = censor * missing + (1. - censor) * (positive + negative)
    return max(wait, observed) if rule == 'adaptive' else observed


def lag_agreement(gap, speed, slip):
    probabilities = [1.] + [0.] * (PHASES - 1)
    for _ in range(gap):
        probabilities = [(1. - slip) * probabilities[index]
                         + slip / 2. * (probabilities[(index + 1) % PHASES] + probabilities[(index - 1) % PHASES])
                         for index in range(PHASES)]
    return fsum(p * (1. - 2. * min((speed * gap + index) % PHASES, (-speed * gap - index) % PHASES) / PHASES)
                for index, p in enumerate(probabilities))


def compare():
    for gap, slip in product(range(1, PHASES + 1), (0., TASK.shift)):
        slow, fast = (lag_agreement(gap, speed, slip) for speed in SPEEDS)
        if gap % 2 == 0 and abs(slow - fast) > 1.e-12:
            raise ValueError('even-lag reports must have equal sign agreement')
        yield dict(gap=gap, slip=slip, slow_agreement=slow, fast_agreement=fast, contrast=slow-fast)


def schedules():
    rules = 'consecutive', 'even_only', 'adaptive'
    for censor, deadline, budget in product((TASK.dropout, .45), (13, 15, 17), (0, 2, 3, 4, 6, 8)):
        accuracy = {rule: value(INITIAL, 1, deadline, budget, censor, rule) / (2 * PHASES) for rule in rules}
        if abs(accuracy['even_only'] - .5) > 1.e-12 or accuracy['adaptive'] + 1.e-12 < accuracy['consecutive']:
            raise ValueError('the schedules must preserve the even-law ambiguity and include the fixed schedule')
        yield dict(censor=censor, deadline=deadline, budget=budget, **accuracy)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'frequency-probe-lag-agreement.csv', list(compare()))
    write_csv(args.output / 'frequency-probe-schedules.csv', list(schedules()))
