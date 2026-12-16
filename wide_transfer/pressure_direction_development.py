"""Check which paired fault directions transfer from nominal to adverse dynamics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import pressure_role_development as source
from wide_transfer.pressure_role_frontier import design_roles
from wide_transfer.scope_monitor_evaluation import MISDIRECTED


DISCLOSED_FIT = range(1841820, 1841832)
FRESH_CHECK = range(1841850, 1841874)
LAWS = ('dynamics', 'aliased', MISDIRECTED)
KNOWN_LIMITS = source.SUPPORT['both_pressure_channels']


def collect(identity):
    return identity, tuple(source.matched_hazards(identity))


def names(patterns):
    return '/'.join(''.join(str(int(bit)) for bit in pattern) for pattern in sorted(patterns))


def assess(family, calibration, checks):
    sampled = {pattern for _, trajectories in calibration for pattern in trajectories}
    declared = sampled | {tuple(False for _ in KNOWN_LIMITS)}
    catalogue = source.catalogue(family)
    ordinary = catalogue.mixtures[catalogue.names.index(catalogue.ordinary)]
    plan = design_roles(ordinary, catalogue.mixtures, KNOWN_LIMITS, hazard_vertices=sorted(declared))
    conservative, _, capped = source.allocations(family)[-1]
    operation = min(.95, plan.operation_cap(source.RISK))
    rows = []
    for (_, law, draw), trajectories in checks:
        observed = {pattern for pattern in trajectories if any(pattern)}
        missing = observed-declared
        raw_risk = source.integrate(trajectories, plan, operation)[0]
        fallback_risk = source.integrate(trajectories, conservative, capped)[0]
        if not missing and raw_risk > plan.first_loss_bound(operation) + 1e-12:
            raise ValueError('the approved joint directions must cover the integrated risk')
        rows.append(dict(family=family, law=law, draw=draw, declared=names(declared), observed=names(observed),
                         unsupported=names(missing), unsupported_requests=sum(item in missing for item in trajectories),
                         operated=operation, supported_bound=plan.first_loss_bound(operation), integrated_harm=raw_risk,
                         box_operation=capped, box_integrated_harm=fallback_risk))
    return rows


def report(output, workers):
    families = [name for name, spec in source.disclosed.FAMILIES.items() if spec.qualified]
    fit = list(product(families, LAWS[:1], DISCLOSED_FIT))
    check = list(product(families, LAWS, FRESH_CHECK))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        traces = dict(pool.map(collect, (*fit, *check), chunksize=4))
    draws = [row for family in families for row in assess(
        family, [(key, traces[key]) for key in fit if key[0] == family],
        [(key, traces[key]) for key in check if key[0] == family])]
    cells = []
    for family, law in product(families, LAWS):
        rows = [row for row in draws if (row['family'], row['law']) == (family, law)]
        cells.append(dict(family=family, law=law, draws=len(rows),
                          pattern_model=rows[0]['declared'], operated=rows[0]['operated'],
                          unsupported_draws=sum(bool(row['unsupported']) for row in rows),
                          unsupported_requests=sum(row['unsupported_requests'] for row in rows),
                          bound_exceeded=sum(row['integrated_harm'] > row['supported_bound'] + 1e-12 for row in rows),
                          harm=mean(row['integrated_harm'] for row in rows),
                          max_harm=max(row['integrated_harm'] for row in rows),
                          box_operation=rows[0]['box_operation'],
                          box_harm=mean(row['box_integrated_harm'] for row in rows)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', draws)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=4, type=int)
    report(**vars(parser.parse_args()))
