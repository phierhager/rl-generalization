"""Exact support and audit power when logging follows compatible policy branches."""

import argparse
from fractions import Fraction
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.conditional_logging_gap import audit_probability, required_logs


def path_propensities(path, predictions, branch_share):
    """Return factual action odds under a reset mixture of policies and balanced branching.

    Each prediction is one frozen policy's commands replayed on the factual public
    history. The policy mixture is uniform. The branching arm draws uniformly
    among distinct commands proposed by policies still compatible with the path.
    """
    if not predictions or any(len(policy) != len(path) for policy in predictions) or not 0 <= branch_share <= 1:
        raise ValueError('supply aligned frozen commands and a valid logging mixture')
    compatible, distinct_mass, parent_mass = tuple(predictions), Fraction(1), Fraction(1)
    initial = len(compatible)
    propensities = []
    for time, action in enumerate(path):
        available = {policy[time] for policy in compatible}
        if action not in available:
            raise ValueError('the registered logging design cannot generate this action path')
        compatible = tuple(policy for policy in compatible if policy[time] == action)
        distinct_mass /= len(available)
        uniform_mass = Fraction(len(compatible), initial)
        child_mass = branch_share * distinct_mass + (1 - branch_share) * uniform_mass
        propensities.append(child_mass / parent_mass)
        parent_mass = child_mass
    return tuple(propensities)


def mass(path, bank, share):
    result = Fraction(1)
    for propensity in path_propensities(path, bank, share):
        result *= propensity
    return result


def bank(horizon, mechanism):
    target = (1,) * horizon
    if mechanism == 'redundant_on_history':
        return (target, *((0,) * horizon for _ in range(horizon)))
    if mechanism == 'successively_diverging':
        return (target, *((1,) * matched + (0,) * (horizon - matched) for matched in range(horizon)))
    raise ValueError('choose a supported diagnostic bank')


def findings():
    mechanisms = 'redundant_on_history', 'successively_diverging'
    loggers = {'uniform_policy': Fraction(0), 'uniform_branch': Fraction(1), 'half_branch': Fraction(1, 2)}
    for mechanism, horizon in product(mechanisms, (4, 8, 12)):
        proposals = bank(horizon, mechanism)
        for name, share in loggers.items():
            masses = {path: mass(path, proposals, share) for path in proposals}
            if sum(masses.values()) != 1:
                raise ValueError('complete paths must partition the logging probability')
            coverage = masses[proposals[0]]
            minimum = required_logs(float(coverage))
            yield dict(mechanism=mechanism, horizon=horizon, logger=name, bank_size=len(proposals),
                       target_probability_exact=str(coverage), target_probability=float(coverage),
                       smallest_path_mass=float(min(masses.values())),
                       resets_for_90_percent_power=minimum,
                       invariant_pass=audit_probability(minimum, float(coverage), 0.),
                       unsafe_pass=audit_probability(minimum, float(coverage), .12))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    write_csv(parser.parse_args().output, list(findings()))
