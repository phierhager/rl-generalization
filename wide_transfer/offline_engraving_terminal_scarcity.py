"""Compute sparse payoff discovery for command policies that ignore the engraving recipe."""

import argparse
from fractions import Fraction
from itertools import product
from math import ceil, factorial, log, log1p
from pathlib import Path

from confirmatory.study import write_csv


def multinomial(counts):
    size = factorial(sum(counts))
    for count in counts:
        size //= factorial(count)
    return size


def episode_outcomes(probability, surfaces):
    full = probability**surfaces
    exactly_one = surfaces * (1-probability) * probability**(surfaces-1)
    return full+exactly_one, full+Fraction(surfaces-1,surfaces)*exactly_one


def threshold(surfaces, target):
    low, high = 0., 1.
    for _ in range(50):
        middle = (low+high)/2
        if episode_outcomes(middle,surfaces)[1] >= target:
            high = middle
        else:
            low = middle
    return high


def calculate():
    factors = [multinomial(counts) for counts in product(range(5),repeat=3) if sum(counts)==4]
    collision = sum(n*n for n in factors)
    options = (('uniform_with_idle', Fraction(collision,12**4)),
               ('uniform_productive', Fraction(collision,9**4)),
               ('best_recipe_blind_plan', Fraction(max(factors),3**4)))
    scores, requirements = [], []
    for surfaces in (3,6,12,24):
        for name,p in options:
            positive,gain = episode_outcomes(p,surfaces)
            scores.append(dict(surfaces=surfaces, controller=name, surface_match=float(p), positive=float(positive),
                               positive_exact=str(positive), gain=float(gain),
                               resets_for_80pct_discovery=ceil(log(.2)/log1p(-float(positive)))))
        for target in (.80,.90):
            requirements.append(dict(surfaces=surfaces, target_gain=target,
                                     required_surface_match=threshold(surfaces,target)))
    return scores, requirements


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--thresholds',type=Path,required=True)
    args = cli.parse_args()
    scores, requirements = calculate()
    write_csv(args.output,scores)
    write_csv(args.thresholds,requirements)
