"""Attribute gains from the new frozen planner on already disclosed mechanisms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import clock_pressure_transfer_runner as frozen
from wide_transfer import contextual_delay_transfer_external as disclosed


NAMESPACE = 'disclosed-clock-and-pressure-stage-attribution'
FAMILIES = disclosed.tasks.JET, disclosed.tasks.SYNDROME, disclosed.tasks.PIGMENT


def evaluate(identity):
    family, law, draw = identity
    result = frozen.compare(disclosed, identity, NAMESPACE)
    rows = []
    for arm, trace in result['arms'].items():
        phases = trace['scores']
        fit = trace['clock_pressure']
        checks = trace['sequence_renewals']
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, **fit,
                         **{phase: phases[phase]['gain'] for phase in ('early', 'sampled', 'final')},
                         cumulative=trace['cumulative_gain'], final_active=phases['final']['active'],
                         exposed=trace['exposed'], raw=trace['any_raw_loss'], paid=trace['paid_loss'],
                         scope=trace['scope_failure'], timely=frozen.timely(result, arm),
                         pressure_charge=sum(receipt[5] for receipt in checks),
                         fit_charge=sum(trial['fit_charge'] for trial in trace['trials']),
                         audit_charge=sum(trial['audit_charge'] for trial in trace['trials'])))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', default=2272100, type=int)
    cli.add_argument('--draws', default=24, type=int)
    cli.add_argument('--workers', default=4, type=int)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    roster = ((family, law, draw) for family, draw in
              product(FAMILIES, range(args.first_draw, args.first_draw + args.draws))
              for law in disclosed.regimes(family))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
