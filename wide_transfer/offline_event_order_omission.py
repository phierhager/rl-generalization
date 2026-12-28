"""Exact payoff effects of omitting decision-relevant evidence in the new tasks."""

import argparse
from fractions import Fraction
from math import comb
from pathlib import Path

from confirmatory.study import write_csv


def gated_payoff(always_correct, remaining, correctness, required):
    chances = [(always_correct + hits, comb(remaining, hits) * correctness ** hits
                * (1-correctness) ** (remaining-hits)) for hits in range(remaining + 1)
               if always_correct + hits >= required]
    horizon = always_correct + remaining
    return sum(proba for _, proba in chances), sum(Fraction(count, horizon) * proba for count, proba in chances)


def row(mechanism, omitted, opportunities, positive, gain):
    return dict(mechanism=mechanism, omitted=omitted, opportunities=opportunities,
                positive_exact=str(positive), positive=float(positive), gain_exact=str(gain), oracle_fraction=float(gain))


def calculations():
    yield row('Tiny Hanabi', 'either the public convention or the partner message', 1, Fraction(1, 2), Fraction(1, 2))
    signal, gain = gated_payoff(7, 14, Fraction(1, 3), 17)
    yield row('nested delimiters', 'both openings after the first opening in each frame', 21, signal, gain)
    for omitted_rate in (Fraction(9, 200), Fraction(3, 25)):
        for horizon in (8, 16, 32):
            signal, gain = gated_payoff(0, horizon, 1 - omitted_rate, horizon - 1)
            yield row('revocable priority', f'cancellations occurring at {float(omitted_rate):.1%}', horizon, signal, gain)


def dependence():
    for error in (Fraction(9, 200), Fraction(3, 25)):
        for horizon in (8, 16, 32):
            _, independent = gated_payoff(0, horizon, 1-error, horizon-1)
            lower = max(Fraction(0), 1 - horizon*error/2)
            upper = 1 - error
            sensitivity = (1-error)**(horizon-2) * (1+horizon*(horizon-2)*error) / horizon
            if not lower <= independent <= upper:
                raise ValueError('the independent model must lie in the sharp marginal-payoff interval')
            yield dict(omission_rate=float(error), commitments=horizon, sharp_lower=float(lower),
                       independent_gain=float(independent), sharp_upper=float(upper),
                       single_slot_sensitivity=float(sensitivity))


def threshold_survival():
    """Evaluate a deterministic binding test on repeated neutral episodes."""
    for error in (Fraction(9, 200), Fraction(3, 25)):
        positive, gain = gated_payoff(0, 8, 1-error, 7)
        for episodes in (1, 4, 8, 16):
            yield dict(omission_rate=float(error), episodes=episodes, independent_gain=float(gain),
                       threshold_consistency=float(positive**episodes),
                       binding_elimination=float(1-positive**episodes))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--dependence-output', type=Path)
    cli.add_argument('--threshold-output', type=Path)
    args = cli.parse_args()
    write_csv(args.output, list(calculations()))
    if args.dependence_output:
        write_csv(args.dependence_output, list(dependence()))
    if args.threshold_output:
        write_csv(args.threshold_output, list(threshold_survival()))
