"""Measure how much matched evidence is needed to trust a narrower risk direction."""

import argparse
from itertools import product
from math import ceil, log, log1p
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import pressure_role_development as source
from wide_transfer.pressure_role_frontier import design_roles
from wide_transfer.pressure_scope_confidence import expanded_vertices


EPSILON_TAIL = .0125
REQUESTS = 380
TEST_OPERATION = .95
CAPS = source.SUPPORT['both_pressure_channels']
ALLOWED = tuple(tuple(bits) for bits in product(*(tuple(sorted({0., cap})) for cap in CAPS)))
NULL = (0., 0., 0., 0.)
RESPONSE = (0., 1., 0., 1.)
EXPECTED = {'zero_nominal_hazard': (NULL,), 'response_only': (NULL, RESPONSE)}


def calibrated_modes(family, corners, leases):
    """Find the largest tolerated unresolved mass on a fixed grid of mixing weights."""
    catalogue = source.catalogue(family)
    ordinary = catalogue.mixtures[catalogue.names.index(catalogue.ordinary)]
    broad = design_roles(ordinary, catalogue.mixtures, CAPS).protected
    focused = design_roles(ordinary, catalogue.mixtures, CAPS, hazard_vertices=corners).protected
    if corners == (NULL,):
        focused = broad
    candidates = {tuple((1.-share)*a+share*b for a, b in zip(broad, focused, strict=True))
                  for share in (0., .25, .5, .75, 1.)}
    feasible, best_ideal = [], float('inf')
    for mode in sorted(candidates):
        def risk(missing):
            hull = expanded_vertices(corners, ALLOWED, missing)
            plan = design_roles(ordinary, (mode,), CAPS, hazard_vertices=hull)
            return plan.cumulative_bound(TEST_OPERATION, REQUESTS, leases)

        ideal = risk(0.)
        best_ideal = min(best_ideal, ideal)
        if ideal > source.RISK:
            continue
        low, high = 0., 1.
        for _ in range(26):
            middle = (low+high)/2.
            if risk(middle) <= source.RISK:
                low = middle
            else:
                high = middle
        feasible.append((low, mode, ideal))
    return max(feasible, default=(0., None, best_ideal))


def study(family, scope, leases):
    residual, mode, ideal = calibrated_modes(family, EXPECTED[scope], leases)
    draws = ceil(log(EPSILON_TAIL)/log1p(-residual)) if 0. < residual < 1. else None
    cap = source.disclosed.FAMILIES[family].horizon + 1
    return dict(family=family, scope=scope, leases=leases, role=TEST_OPERATION, episodes=REQUESTS,
                ideal_harm=ideal, maximum_unexplained_mass=residual, zero_unexplained_matched_draws=draws,
                reserved_interactions=None if draws is None else len(CAPS)*draws*cap,
                reserved_with_safe_stratum_known=None if draws is None else sum(limit > 0. for limit in CAPS)*draws*cap,
                probe_strata=mode, alpha=EPSILON_TAIL)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    families = [name for name, spec in source.disclosed.FAMILIES.items() if spec.qualified]
    write_csv(args.output, [study(*case) for case in product(families, EXPECTED, (1, 3))])
