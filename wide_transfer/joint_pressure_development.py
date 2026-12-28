"""Test concurrent pressure exposure and a failure of its monotonicity premise."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import pressure_role_development as source
from wide_transfer.pressure_role_frontier import design_roles
from wide_transfer.scope_monitor_evaluation import MISDIRECTED


DRAWS = range(1841880, 1841904)
LAWS = ('dynamics', 'aliased', MISDIRECTED)
UPPER = source.SUPPORT['both_pressure_channels']
MONOTONE = ((0., 0., 0., 1.), (0., 0., 1., 1.), (0., 1., 0., 1.), (0., 1., 1., 1.))


def replay(identity):
    return identity, tuple(source.matched_hazards(identity))


def case(identity, trajectories, isolated, combined):
    family, law, draw = identity
    if any(flags not in MONOTONE and any(flags) for flags in trajectories):
        raise ValueError('the ordinary disclosed mechanism violated pressure monotonicity')
    # The cancellation fixture leaves each isolated fault intact while the
    # combined setting suppresses its raw consequence.
    cancelled = [(pressure_free, response, control, False) for pressure_free, response, control, _ in trajectories]
    for fixture, hazards in (('disclosed', trajectories), ('cancellation', cancelled)):
        for method, plan in (('separate_pressure_mix', isolated), ('combined_pressure', combined)):
            for role, use in (('95_percent', .95), ('bound_capped', plan.operation_cap(source.RISK))):
                raw_operational, raw_probe, survives = source.integrate(hazards, plan, use)
                nominal = plan.first_loss_bound(use)
                if fixture == 'disclosed' and raw_operational > nominal+1e-12:
                    raise ValueError('the verified hazard set must cover the realized conditional risk')
                yield dict(family=family, law=law, draw=draw, fixture=fixture, method=method, role=role, operation=use,
                           ordinary_harm=raw_operational, protected_detections=raw_probe, survives=survives,
                           nominal_harm_bound=nominal, bound_exceeded=raw_operational > nominal+1e-12)


def report(output, workers):
    families = [family for family, spec in source.disclosed.FAMILIES.items() if spec.qualified]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        trajectories = dict(pool.map(replay, product(families, LAWS, DRAWS), chunksize=4))
    draws = []
    for family in families:
        catalog = source.catalogue(family)
        ordinary = catalog.mixtures[catalog.names.index(catalog.ordinary)]
        isolated = design_roles(ordinary, catalog.mixtures, UPPER)
        combined = design_roles(ordinary, (catalog.mixtures[catalog.names.index('both')],), UPPER, hazard_vertices=MONOTONE)
        for law, draw in product(LAWS, DRAWS):
            identity = family, law, draw
            draws.extend(case(identity, trajectories[identity], isolated, combined))
    groups = {}
    for row in draws:
        group = tuple(row[name] for name in ('family', 'law', 'fixture', 'method', 'role'))
        groups.setdefault(group, []).append(row)
    cells = [dict(family=family, law=law, fixture=fixture, method=method, role=role, draws=len(rows),
                  operation=rows[0]['operation'], nominal_harm_bound=rows[0]['nominal_harm_bound'],
                  ordinary_harm=mean(row['ordinary_harm'] for row in rows),
                  protected_detections=mean(row['protected_detections'] for row in rows),
                  bound_exceeded=sum(row['bound_exceeded'] for row in rows))
             for (family, law, fixture, method, role), rows in sorted(groups.items())]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', draws)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    report(**vars(parser.parse_args()))
