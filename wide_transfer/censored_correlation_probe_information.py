"""Compute latent-mode decision accuracy for protected probes with censored signs."""

import argparse
from collections import Counter
from functools import cache
from itertools import product
from math import comb, fsum, prod
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv


DEADLINES = range(12, 17)
BUDGETS = (0, 2, 3, 4, 5, 6, 8, 12)
CHANNELS = {'registered': (.027, .085), 'noisier': (.11, .23), 'frequent_censoring': (.027, .45)}
RULES = 'consecutive', 'verified_odd_spacing', 'even_spacing'


@cache
def accuracy(gaps, noise):
    """Evaluate MAP accuracy on the informative gaps conditional on received times."""
    repeated = tuple(sorted(Counter(d for d in gaps if d % 2).items()))
    probabilities = tuple(.5 * (1. + (1. - 2. * noise) ** d) for d, _ in repeated)
    values = []
    for same in product(*(range(n + 1) for _, n in repeated)):
        multiplicity = prod(comb(n, k) for (_, n), k in zip(repeated, same, strict=True))
        terms = tuple(zip(repeated, same, probabilities, strict=True))
        first = prod(p ** k * (1. - p) ** (n - k) for (_, n), k, p in terms)
        second = prod((1. - p) ** k * p ** (n - k) for (_, n), k, p in terms)
        values.append(multiplicity * max(first, second))
    return .5 * fsum(values)


@cache
def sequences(age, last, deadline, probes, rule, censor):
    """Propagate report gaps and charged probes, retaining only informative gaps."""
    if age > deadline or probes == 0:
        return {((), 0): 1.}
    even_only = rule == 'even_spacing' and age % 2
    odd_gap_only = rule == 'verified_odd_spacing' and last and (age - last) % 2 == 0
    if even_only or odd_gap_only:
        return sequences(age + 1, last, deadline, probes, rule, censor)
    output = Counter()
    for detected, mass in ((False, censor), (True, 1. - censor)):
        gap = (age - last,) if detected and last and (age - last) % 2 else ()
        for (suffix, spent), probability in sequences(age + 1, age if detected else last, deadline,
                                                      probes - 1, rule, censor).items():
            output[tuple(sorted(gap + suffix)), spent + 1] += mass * probability
    return dict(output)


def compare(deadline, budget, rule, noise, censor):
    trials = sequences(1, 0, deadline, budget, rule, censor)
    if abs(fsum(trials.values()) - 1.) > 1.e-12:
        raise ValueError('the integrated censoring paths must form a distribution')
    return dict(accuracy=fsum(probability * accuracy(gaps, noise) for (gaps, _), probability in trials.items()),
                no_informative_pairs=fsum(probability for (gaps, _), probability in trials.items() if not gaps),
                probes=fsum(probability * spent for (_, spent), probability in trials.items()))


def check():
    for noise, censor in CHANNELS.values():
        for deadline in DEADLINES:
            for budget in BUDGETS:
                two = compare(deadline, budget, 'even_spacing', noise, censor)
                if abs(two['accuracy'] - .5) > 1.e-12 or abs(two['no_informative_pairs'] - 1.) > 1.e-12:
                    raise ValueError('an even-spaced tape cannot identify the transition mode')
        first = compare(2, 2, 'consecutive', noise, censor)
        analytical = .5 + (1. - censor) ** 2 * (.5 - noise)
        if abs(first['accuracy'] - analytical) > 1.e-12:
            raise ValueError('the two-query channel has an exact closed-form accuracy')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    check()
    rows = []
    for scenario, budget, rule in product(CHANNELS, BUDGETS, RULES):
        values = [compare(deadline, budget, rule, *CHANNELS[scenario]) for deadline in DEADLINES]
        rows.append(dict(channel=scenario, budget=budget, schedule=rule,
                         **{name:mean(row[name] for row in values) for name in values[0]}))
    write_csv(args.output, rows)
