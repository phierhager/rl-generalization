"""Calculate the chance that both signal contexts support an action comparison."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import binom

from confirmatory.study import write_csv


def validate(actions, repeats, minimum, rates):
    if actions < 3 or repeats < 0 or minimum < 1 or min(rates) < 0 or sum(rates) > 1.:
        raise ValueError('supply a reference, two distinct actions, a sample budget, and valid cue probabilities')


def at_reset(actions, repeats, minimum, rates):
    """One fitting half, with the same planned number of resets for each action."""
    validate(actions, repeats, minimum, rates)
    left, right = rates
    if left == 0. or right == 0. or repeats < 2 * minimum:
        return 0.
    counts = np.arange(minimum, repeats - minimum + 1)
    right_given_remaining = right / (1. - left)
    reference = binom.pmf(counts, repeats, left) @ binom.sf(minimum - 1, repeats - counts, right_given_remaining)
    responses = binom.sf(minimum - 1, repeats, np.asarray(rates))
    return float(reference * responses.prod())


def mark_complete(counts, actions, minimum):
    """Chance that the reference and one required action fill their context quotas."""
    full, partial = np.divmod(counts, actions)
    chance = partial * (partial - 1) / (actions * (actions - 1))
    return np.where(full >= minimum, 1., np.where(full == minimum - 1, chance, 0.))


def at_context(actions, repeats, minimum, rates, *, context_sizes=None):
    """One fitting half, with a random command permutation per observed context."""
    validate(actions, repeats, minimum, rates)
    left, right = rates
    if left == 0. or right == 0.:
        return 0.
    total = actions * repeats
    counts = np.arange(total + 1)
    mass = binom.pmf(counts, total, left)
    left_size, right_size = context_sizes if context_sizes is not None else (actions, actions)
    if not 2 <= min(left_size, right_size) <= max(left_size, right_size) <= actions:
        raise ValueError('each context requires the reference and its candidate command')
    meets_left = mark_complete(counts, left_size, minimum)
    meets_right = mark_complete(counts, right_size, minimum)
    conditional = right / (1. - left)
    chance = 0.
    for left_count in np.flatnonzero(meets_left * mass):
        remaining = total - left_count
        right_counts = counts[:remaining + 1]
        right_coverage = binom.pmf(right_counts, remaining, conditional) @ meets_right[:remaining + 1]
        chance += mass[left_count] * meets_left[left_count] * right_coverage
    return float(chance)


def report(output):
    rows = []
    for actions, hit_rate, left_given_hit in product((3, 5), (.70, .99), (.10, .25, .50)):
        rates = hit_rate * left_given_hit, hit_rate * (1. - left_given_hit)
        for repeats in (3, 4, 5, 6, 8, 10, 12, 16, 20, 24):
            reset_probability = at_reset(actions, repeats, 2, rates)
            context_probability = at_context(actions, repeats, 2, rates)
            known_shortlist = at_context(actions, repeats, 2, rates, context_sizes=(2, 2))
            rows.append(dict(actions=actions, cue_rate=hit_rate, minority_given_cue=left_given_hit, repeats_per_half=repeats,
                             protected_resets=2 * actions * repeats,
                             reset_assigned_both_halves=reset_probability ** 2,
                             context_assigned_both_halves=context_probability ** 2,
                             known_shortlist_both_halves=known_shortlist ** 2))
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    settings = parser.parse_args()
    report(settings.output)
