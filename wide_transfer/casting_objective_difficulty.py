"""Compute which casting objective changes require a different terminal stock."""

import argparse
from fractions import Fraction
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.live_inventory_scope_transfer_external_tasks import CoProductCasting


def stocks(task, profile, budget):
    reachable = {((0,) * task.axes, budget)}
    for stage in range(task.stages):
        reachable = {task.cast(stock, charge, profile, stage, command, 'stationary')
                     for stock, charge in reachable for command in task.commands}
    return sorted({stock for stock, _ in reachable})


def difficulty(task, budget):
    denominator = (task.radix - 1) ** 3
    for profile in range(task.axes):
        reachable = stocks(task, profile, budget)
        old_weights = task.weights[profile]
        new_weights = task.weights[(profile + 1) % task.axes]
        old = [sum(int(weight) * level ** 3 for weight, level in zip(old_weights, stock, strict=True))
               for stock in reachable]
        new = [sum(int(weight) * level ** 3 for weight, level in zip(new_weights, stock, strict=True))
               for stock in reachable]
        old_best, new_best = max(old), max(new)
        from_old = [Fraction(right, new_best) for left, right in zip(old, new, strict=True) if left == old_best]
        from_new = [Fraction(left, old_best) for left, right in zip(old, new, strict=True) if right == new_best]
        for law, maximum in [('stationary', old_best), ('objective', new_best)]:
            oracle, _ = task.best((0,) * task.axes, budget, profile, 0, law)
            if abs(oracle - maximum / denominator) > 1.e-12:
                raise ValueError('reachable terminal stocks must recover the simulator oracle')
        yield dict(budget=budget, profile=profile, reachable_stocks=len(reachable),
                   stationary_oracle=old_best / denominator, objective_oracle=new_best / denominator,
                   common_optimal_stocks=sum(left == old_best and right == new_best
                                             for left, right in zip(old, new, strict=True)),
                   old_optimal_under_new_lower=float(min(from_old)),
                   old_optimal_under_new_upper=float(max(from_old)),
                   new_optimal_under_old_lower=float(min(from_new)),
                   new_optimal_under_old_upper=float(max(from_new)),
                   best_fixed_profile_min=float(max(min(Fraction(left, old_best), Fraction(right, new_best))
                                                    for left, right in zip(old, new, strict=True))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, [row for budget in range(1, CoProductCasting.charge + 1)
                            for row in difficulty(CoProductCasting, budget)])
