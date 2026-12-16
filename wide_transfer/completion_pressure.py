"""Compare exact-policy stress with a matched ordered-command challenge."""

from itertools import product


def check(prefix, candidate, probe):
    """The callers supply charged pressure resets with a common draw per comparison."""
    candidate_harms = probe_harms = interactions = 0
    for index, pair in enumerate(product(range(3), repeat=2)):
        seed = f'{prefix}:stress:{index}'
        gain, charged = candidate(seed)
        candidate_harms += gain < 0.
        interactions += charged
        gain, charged = probe(seed, pair * 4)
        probe_harms += gain < 0.
        interactions += charged
    return candidate_harms, probe_harms, interactions
