"""Exact payoff opportunities for the two sparse held-out mechanisms."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import observation_live_credit_transfer_external as design
from wide_transfer.observation_live_credit_transfer_tasks import GOAL, HEADINGS, LAVA, MARK, RESONANCE, SIDE
from wide_transfer.observation_live_credit_transfer_tasks import NativeLavaGap as lava
from wide_transfer.observation_live_credit_transfer_tasks import ResonanceDemultiplexing as task
from wide_transfer.panel import REGIMES


CUES, ERROR = 5, Fraction(37, 1_000)
CHANNELS, LOSS_ALLOWANCE = 3, 2
COMMANDS = len(task.actions)
GRADE = Fraction(1_983, 2_000)


def money(decisions, success, required, active):
    """Return positive-payout probability and expected normalized gain."""
    probabilities = [(hits, comb(active, hits) * success ** hits * (1-success) ** (active-hits))
                     for hits in range(required, active + 1)]
    return sum(p for _, p in probabilities), sum(p * hits * GRADE / decisions for hits, p in probabilities)


def one_group():
    """Count the public two-reading keys for the three ordered commitments."""
    counts = Counter()
    for times in combinations(range(22, task.period), CHANNELS):
        for order in permutations(range(CHANNELS)):
            keys = tuple(sorted((channel, order[i-1] if i and times[i]-times[i-1] == 1 else -1)
                                for i, channel in enumerate(order)))
            counts[keys] += 1
    return counts


def repeated():
    decisions = CHANNELS * task.groups
    cutoff = decisions - LOSS_ALLOWANCE
    group = one_group()
    # Count exposure multiplicities, since labels of context assignments are exchangeable.
    signatures = Counter()
    for groups in product(group.items(), repeat=task.groups):
        keys = Counter(key for path, _ in groups for key in path)
        multiplicities = Counter(keys.values())
        weight = 1
        for _, count in groups:
            weight *= count
        signatures[len(keys), multiplicities[1], multiplicities[2]] += weight
    denominator = sum(group.values()) ** task.groups
    odds = Fraction(1, COMMANDS-1)
    payout = gain = Fraction(0)
    for (distinct, singles, doubles), count in signatures.items():
        all_active = Fraction(COMMANDS-1, COMMANDS) ** distinct
        weight = Fraction(count, denominator) * all_active
        multipliers = 1, singles * odds, doubles * odds + comb(singles, 2) * odds ** 2
        for inactive, factor in enumerate(multipliers):
            p, g = money(decisions, Fraction(1, CHANNELS), cutoff, decisions-inactive)
            payout += weight * factor * p
            gain += weight * factor * g
    return payout, gain


def bayes_accuracy():
    success = Fraction(0)
    for readings in product(range(CHANNELS), repeat=CUES):
        counts = tuple(readings.count(tone) for tone in range(CHANNELS))
        maximum = max(counts)
        if counts[0] == maximum:
            likelihood = (1-ERROR) ** counts[0] * (ERROR / (CHANNELS-1)) ** (CUES-counts[0])
            success += likelihood / counts.count(maximum)
    return success


def lava_course(gap, objective, dropout):
    """Propagate uniform command probabilities over the native course geometry."""
    states = {((1, 1), 0, False): 1}
    won = 0
    denominator = 4 * dropout.denominator
    for _ in range(lava.per_course):
        won *= denominator
        following = Counter()
        for (cell, facing, marked), weight in states.items():
            for direction in (-1, 0, 1):
                following[cell, (facing + direction) % 4, marked] += weight * dropout.denominator
            following[cell, facing, marked] += weight * dropout.numerator
            dx, dy = HEADINGS[facing]
            target = cell[0] + dx, cell[1] + dy
            if not all(0 < coordinate < SIDE-1 for coordinate in target):
                target = cell
            advance = weight * (dropout.denominator - dropout.numerator)
            if target == GOAL:
                if marked or not objective:
                    won += advance
            elif target[0] != gap[0] or target == gap:
                following[target, facing, marked or target == MARK] += advance
        states = following
    return Fraction(won, denominator ** lava.per_course)


def result(family, law, method, probability, gain):
    return dict(family=family, law=law, method=method, positive_probability=float(probability),
                expected_gain=float(gain), positive_probability_exact=str(probability), expected_gain_exact=str(gain),
                find_in_16=float(1 - (1-probability)**16), find_in_48=float(1 - (1-probability)**48))


def records():
    design.lock()
    decisions = task.groups * CHANNELS
    cutoff = decisions - LOSS_ALLOWANCE
    uniform = money(decisions, Fraction(1, COMMANDS), cutoff, decisions)
    blind_upper = money(decisions, Fraction(1, CHANNELS), cutoff, decisions)
    diagnostic = money(decisions, bayes_accuracy(), cutoff, decisions)
    for method, (probability, gain) in (('uniform_command', uniform), ('repeated_public_pair', repeated()),
                                        ('blind_without_keep_upper', blind_upper), ('public_bayes_witness', diagnostic)):
        yield result(RESONANCE, 'observation', method, probability, gain)
    gaps = tuple(product(range(2, SIDE-2), range(1, SIDE-1)))
    for law in REGIMES:
        dropout = Fraction(9, 200) if law == 'dynamics' else Fraction(0)
        clear = sum(lava_course(gap, law == 'objective', dropout) for gap in gaps) / len(gaps)
        positive = 1 - (1-clear) ** lava.courses
        yield result(LAVA, law, 'uniform_command', positive, clear * Fraction(1_981, 2_000))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    write_csv(args.output, list(records()))
