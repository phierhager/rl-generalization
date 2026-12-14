"""Estimate how often protected clause-assignment logs distinguish an objective."""

import argparse
from functools import lru_cache
from itertools import product
from math import ceil, log, log1p
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.shared_program_external_tasks import ClauseAssembly, satisfies


SAMPLES = 16_384
VARIABLES = ClauseAssembly.VARS
ASSIGNMENTS = 1 << VARIABLES
ALL = (1 << ASSIGNMENTS) - 1


@lru_cache(maxsize=None)
def accepted(clause):
    return sum(1 << choice for choice in range(ASSIGNMENTS) if satisfies(choice, clause))


def feasible(clauses):
    compatible = ALL
    for clause in clauses:
        compatible &= accepted(clause)
    while compatible:
        lowest = compatible & -compatible
        yield lowest.bit_length() - 1
        compatible ^= lowest


def objective_endpoints(clauses, weights):
    costs = [
        sum(weight for index, weight in enumerate(weights) if assignment >> index & 1)
        for assignment in feasible(clauses)
    ]
    lower, upper = min(costs), max(costs)
    exclusive = costs.count(lower) + costs.count(upper) if lower != upper else 0
    return len(costs), exclusive, lower == upper


def catalogue(cohort, index, changed):
    task = ClauseAssembly(f'disclosed-clause-objective:{cohort}:{index}', 'stationary')
    task.initialize()
    return tuple(task.sign(clause, changed) for clause in task.clauses), task.weights


def direct_endpoints(clauses, weights):
    assignments = [
        sum(bit * weight for bit, weight in zip(bits, weights, strict=True))
        for bits in product((0, 1), repeat=len(weights))
        if all(bits[left] == left_sign or bits[right] == right_sign
               for left, right, left_sign, right_sign in clauses)
    ]
    ordered = sorted(assignments)
    smallest, largest = ordered[0], ordered[-1]
    distinguishing = sum((cost == smallest) != (cost == largest) for cost in assignments)
    return len(assignments), distinguishing, smallest == largest


def summary(cohort, changed):
    loggers = ('uniform_commands', 'binary_assignments', 'feasible_assignments', 'targeted_extremum')
    totals = dict.fromkeys(loggers, 0.)
    compatible = 0
    common = 0
    for index in range(SAMPLES):
        clauses, weights = catalogue(cohort, index, changed)
        size, exclusive, equal = objective_endpoints(clauses, weights)
        if index < 128 and (size, exclusive, equal) != direct_endpoints(clauses, weights):
            raise ValueError('the bit-mask and direct enumerations must agree on feasibility and objective evidence')
        compatible += size
        common += equal
        totals['uniform_commands'] += exclusive / (4 ** VARIABLES)
        totals['binary_assignments'] += exclusive / ASSIGNMENTS
        totals['feasible_assignments'] += exclusive / size
        totals['targeted_extremum'] += not equal
    for logger, aggregate in totals.items():
        rate = aggregate / SAMPLES
        logs = ceil(log(.05) / log1p(-rate)) if 0 < rate < 1 else (1 if rate else None)
        yield dict(cohort=cohort, law='signed_clause_edit' if changed else 'stationary', logger=logger,
                   catalogues=SAMPLES, mean_feasible=compatible / SAMPLES, common_objective_share=common / SAMPLES,
                   distinguishing_rate=rate, logs_for_95=logs, expected_witnesses_at_160=160 * rate)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    write_csv(args.output, [row for name in ('primary', 'replicate') for changed in (False, True)
                           for row in summary(name, changed)])
