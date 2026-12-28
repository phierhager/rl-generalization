"""Calculate attainable correctness and query cost for the registered noisy reports."""

import argparse
from fractions import Fraction
from functools import cache
from itertools import product
from math import comb
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import readout_recovery_external_panel as panel
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.recurrent_failure_budget_development import pressure
from wide_transfer.recurrent_screen_evaluation import INTERVALS


ONE = Fraction(1)
HALF = Fraction(1, 2)


def fixed_accuracy(accuracy, count):
    return sum(comb(count, hits)*accuracy**hits*(ONE-accuracy)**(count-hits)
               * (ONE if 2*hits > count else HALF) for hits in range((count+1)//2, count+1))


def upper_frontier(points):
    best = {}
    for cost, value in points:
        best[cost] = max(best.get(cost, Fraction(0)), value)
    hull = []
    for cost, value in sorted(best.items()):
        if hull and value <= hull[-1][1]:
            continue
        while len(hull) >= 2:
            left, center = hull[-2:]
            if (center[1]-left[1])*(cost-center[0]) > (value-center[1])*(center[0]-left[0]):
                break
            hull.pop()
        hull.append((cost, value))
    return tuple(hull)


def stopping_frontier(accuracy, limit):
    if not HALF <= accuracy < ONE or limit < 0:
        raise ValueError('use a binary report accuracy from one half to below one and a nonnegative report limit')

    @cache
    def choices(count, ones):
        positive = accuracy**ones*(ONE-accuracy)**(count-ones)
        negative = (ONE-accuracy)**ones*accuracy**(count-ones)
        posterior = positive/(positive+negative)
        stop = Fraction(0), max(posterior, ONE-posterior)
        if count == limit:
            return (stop,)
        next_one = posterior*accuracy+(ONE-posterior)*(ONE-accuracy)
        continued = ((ONE+(ONE-next_one)*left[0]+next_one*right[0], (ONE-next_one)*left[1]+next_one*right[1])
                     for left, right in product(choices(count+1, ones), choices(count+1, ones+1)))
        return upper_frontier((stop, *continued))

    return choices(0, 0)


def minimum_reports(frontier, target):
    if target <= frontier[0][1]:
        return frontier[0][0]
    for (start_cost, start_value), (end_cost, end_value) in zip(frontier, frontier[1:]):
        if start_value < target <= end_value:
            return start_cost+(end_cost-start_cost)*(target-start_value)/(end_value-start_value)
    return None


def report(output):
    task = panel.NoisySampleIntegration
    design = pressure(panel.protected.capability(task).catalogue)
    shares = [Fraction(str(min(OPERATIONAL, design.operation_cap(allocation)))) for allocation in INTERVALS]
    credit = Fraction('0.993')
    limit = len(task.queries)
    rows = []
    for law, accuracy in (('stationary', Fraction(str(task.accuracy))), ('dynamics', Fraction(str(task.accuracy))-Fraction('.012'))):
        frontier = stopping_frontier(accuracy, limit)
        if frontier[-1][1] != fixed_accuracy(accuracy, limit):
            raise ValueError('the stopping frontier must recover full-information majority accuracy')
        for mode, share in zip(('initial', 'after_protected_loss'), shares, strict=True):
            for target in map(Fraction, ('.8', '.85', '.9')):
                costs = [count for count in range(limit+1) if fixed_accuracy(accuracy, count)*credit*share >= target]
                adaptive = minimum_reports(frontier, target/(credit*share))
                rows.append(dict(law=law, interval=mode, operating_share=float(share), report_accuracy=float(accuracy),
                                 offered_target=float(target), fixed_reports=min(costs) if costs else None,
                                 minimum_expected_reports=float(adaptive) if adaptive is not None else None,
                                 maximum_offered_gain=float(frontier[-1][1]*credit*share),
                                 offered_gain_two_reports=float(fixed_accuracy(accuracy, 2)*credit*share)))
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    report(parser.parse_args().output)
