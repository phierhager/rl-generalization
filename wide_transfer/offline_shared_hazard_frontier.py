"""Bound paired gains and repeated deviation under ambiguity about hazard dependence."""

import argparse
from fractions import Fraction
from math import ceil, log, log1p
from pathlib import Path

from confirmatory.study import write_csv


def subdivide(coefficients, weight):
    left, right = [coefficients[0]], [coefficients[-1]]
    while len(coefficients) > 1:
        coefficients = tuple((1 - weight) * before + weight * after
                             for before, after in zip(coefficients, coefficients[1:]))
        left.append(coefficients[0])
        right.append(coefficients[-1])
    return tuple(left), tuple(reversed(right))


def range_bound(ordinates, depth):
    """Enclose the minimum and maximum of a Bernstein polynomial on the unit interval."""
    deltas = tuple(after - before for before, after in zip(ordinates, ordinates[1:]))
    if min(deltas, default=0) >= 0 or max(deltas, default=0) <= 0:
        return min(ordinates[0], ordinates[-1]), max(ordinates[0], ordinates[-1])
    if depth == 0:
        return min(ordinates), max(ordinates)
    left, right = subdivide(ordinates, Fraction(1, 2))
    low_left, high_left = range_bound(left, depth - 1)
    low_right, high_right = range_bound(right, depth - 1)
    return min(low_left, low_right), max(high_left, high_right)


def expected_gain_examples():
    cases = {
        'shared_nuisance_cancels': (('.2', '.45', '.7'), ('.4', '.5', '.9')),
        'extreme_models_miss_interior_harm': (('.6', '.6', '.6'), ('.8', '0', '.8')),
    }
    for name, (reference, candidate) in cases.items():
        baseline = tuple(map(Fraction, reference))
        proposal = tuple(map(Fraction, candidate))
        paired = tuple(left - right for left, right in zip(proposal, baseline, strict=True))
        lo, hi = range_bound(paired, 16)
        unpaired = range_bound(proposal, 16)[0] - range_bound(baseline, 16)[1]
        yield dict(example=name, lower_gain=float(lo), upper_gain=float(hi),
                   independent_extrema_lower=float(unpaired), endpoint_lower=float(min(paired[0], paired[-1])))


def dependence_examples(horizons):
    q = Fraction('.004')
    threshold = Fraction('.05')
    clean_reward, failed_loss = Fraction('.75'), Fraction('.2')
    paired_disagreement = 2 * q * (1 - q)
    for horizon in horizons:
        rows = {}
        for law in ('episode_shared', 'independent_events'):
            allowable = [(0, Fraction(0), Fraction(0))]
            for deviations in range(1, horizon + 1):
                risk = q if law == 'episode_shared' else 1 - (1 - q) ** deviations
                gain = (1 - risk) * clean_reward * deviations / horizon - risk * failed_loss
                if risk <= threshold and gain > 0:
                    allowable.append((deviations, risk, gain))
            rows[law] = allowable[-1]
        for law, (deviations, risk, gain) in rows.items():
            full_independent_risk = 1 - (1 - q) ** horizon
            full_risk = q if law == 'episode_shared' else full_independent_risk
            if full_risk <= threshold:
                unrestricted_mix = exposed_mix = Fraction(1)
            else:
                unrestricted_mix = threshold / full_risk
                long_schedule_share = (threshold - q) / (full_risk - q)
                exposed_mix = (1 + (horizon - 1) * long_schedule_share) / horizon
            yield dict(horizon=horizon, dependence=law, deviations=deviations,
                       displacement=float(Fraction(deviations, horizon)), harm=float(risk), gain=float(gain),
                       displacement_with_unconditional_mix=float(unrestricted_mix),
                       displacement_with_exposed_mix=float(exposed_mix),
                       risk_if_full_and_independent=float(full_independent_risk),
                       paired_challenges_for_95_percent=ceil(log(.05) / log1p(-float(paired_disagreement))))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--gain-examples', type=Path, required=True)
    cli.add_argument('--dependence-examples', type=Path, required=True)
    args = cli.parse_args()
    write_csv(args.gain_examples, list(expected_gain_examples()))
    write_csv(args.dependence_examples, list(dependence_examples((16, 32, 64, 128))))
