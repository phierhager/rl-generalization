"""Calculate exact same-scenario harm bounds from randomized return marginals."""

import argparse
from fractions import Fraction
from pathlib import Path

from confirmatory.study import write_csv


def harmful_pairing(candidate, reference):
    """Return the sharp minimum and maximum probability of a strictly lower return."""
    if sum(candidate.values()) != 1 or sum(reference.values()) != 1:
        raise ValueError('the candidate and reference marginals must each have unit mass')
    candidate_below = reference_at = Fraction(0)
    lower = safe = Fraction(0)
    for value in sorted(candidate.keys() | reference.keys()):
        reference_at += reference.get(value, 0)
        safe = max(safe, reference_at - candidate_below)
        candidate_below += candidate.get(value, 0)
        lower = max(lower, candidate_below - reference_at)
    return lower, 1 - safe


def mean_return(distribution):
    return sum(value * probability for value, probability in distribution.items())


def independent_harm(candidate, reference):
    return sum(left_mass * right_mass for left, left_mass in candidate.items()
               for right, right_mass in reference.items() if left < right)


def allocation(profiles, risks, budget):
    """Maximize expected improvement with one released continuation per public stratum."""
    rates = dict.fromkeys(profiles, Fraction(0))
    improvements = {name: mean_return(candidate) - mean_return(reference)
                    for name, (_, candidate, reference) in profiles.items()}
    free = [name for name in profiles if risks[name] == 0 and improvements[name] > 0]
    for name in free:
        rates[name] = Fraction(1)
    traded = (name for name in profiles if risks[name] and improvements[name] > 0)
    for name in sorted(traded, key=lambda key: improvements[key] / risks[key], reverse=True):
        binding_risk = profiles[name][0] * risks[name]
        rates[name] = min(Fraction(1), budget / binding_risk)
        budget -= binding_risk * rates[name]
    return rates


def distribution(*values):
    weight = Fraction(1, len(values))
    return {Fraction(value): weight * values.count(value) for value in values}


def fixtures():
    uncertain = (Fraction('.25'), distribution('.4', '.85'), distribution('.3', '.7'))
    return {
        'public_strata': {
            'separated': (Fraction('.4'), distribution('.45', '.75'), distribution('.2', '.4')),
            'ambiguous': uncertain,
            'weak_tradeoff': (Fraction('.2'), distribution('.3', '.95'), distribution('.4', '.8')),
        },
        'matched_initial_cue': {
            'separated': (Fraction('.4'), distribution('.45', '.75'), distribution('.2', '.4')),
            'ambiguous_low': (Fraction('.125'), distribution('.4'), distribution('.3')),
            'ambiguous_high': (Fraction('.125'), distribution('.85'), distribution('.7')),
            'weak_tradeoff': (Fraction('.2'), distribution('.3', '.95'), distribution('.4', '.8')),
        },
    }


def evaluate():
    for world, profiles in fixtures().items():
        bounds = {name: harmful_pairing(candidate, reference)
                  for name, (_, candidate, reference) in profiles.items()}
        for rule, risks in (
            ('assumed_independent_outcomes', {name: independent_harm(candidate, reference)
                                              for name, (_, candidate, reference) in profiles.items()}),
            ('sharp_upper_harm', {name: upper for name, (_, upper) in bounds.items()}),
        ):
            rates = allocation(profiles, risks, Fraction('.05'))
            oracle = sum(mass * (mean_return(candidate) - mean_return(reference))
                         for mass, candidate, reference in profiles.values())
            gain = lower = upper = assumed = displacement = Fraction(0)
            for name, (mass, candidate, reference) in profiles.items():
                selected = mass * rates[name]
                displacement += selected
                gain += selected * (mean_return(candidate) - mean_return(reference))
                lower += selected * bounds[name][0]
                upper += selected * bounds[name][1]
                assumed += selected * risks[name]
            yield dict(world=world, rule=rule, gain=float(gain), oracle=float(oracle),
                       oracle_fraction=float(gain / oracle), displacement=float(displacement),
                       harm_lower=float(lower), harm_upper=float(upper), assumed_harm=float(assumed))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    write_csv(args.output, list(evaluate()))
