"""Disentangle periodic pressure coverage from contextual delay learning after disclosure."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import contextual_delay_live_development as learner
from wide_transfer import contextual_delay_transfer_external as disclosed
from wide_transfer import staggered_pressure_clock_development as timing


FAMILIES = disclosed.tasks.JET, disclosed.tasks.SYNDROME, disclosed.tasks.PIGMENT
BASELINE, SPREAD, RANDOM, TIGHT = ARMS = ('paired_pressure', 'staggered_pressure',
                                          'randomized_pressure', 'tighter_staggered_pressure')
NAMESPACE = 'disclosed-contextual-delay-pressure-clock'
recovery = disclosed.study.recovery
runtime = recovery.monitor.runtime


def runner(design, identity, namespace, arm):
    with recovery.checked_recovery(watch_commands=True, repair_frame=True, repair_commands=True):
        base = runtime.PressureMemoryRenewal
        if arm == BASELINE:
            return learner.operate(design, identity, namespace, learner.DIRECTIONAL)
        schedule = timing.Randomized if arm == RANDOM else timing.Staggered

        class Renewal(schedule, base):
            pass

        interval = 1024 if arm == TIGHT else timing.INTERVAL
        with patch.object(runtime, 'PressureMemoryRenewal', Renewal), patch.object(timing, 'INTERVAL', interval):
            return learner.operate(design, identity, namespace, learner.DIRECTIONAL)


def compare(identity, namespace=NAMESPACE):
    family, law, draw = identity
    shared = None
    for arm in ARMS:
        result, _ = runner(disclosed, identity, namespace, arm)
        trace, = result.pop('arms').values()
        if shared is not None and result != shared:
            raise ValueError('pressure schedules must face matching hidden edit times and reset streams')
        shared = result
        edit = result['switch']
        checks = trace['sequence_renewals']
        alarms = [(point - edit, cause) for point, cause in trace['alarms'] if point >= edit]
        first, cause = min(alarms, default=(None, None))
        clocks = trace['scores']
        yield dict(family=family, law=law, draw=draw, arm=arm, switch=edit, initial=trace['initial'],
                   **{phase: clocks[phase]['gain'] for phase in ('early', 'sampled', 'final')},
                   cumulative=trace['cumulative_gain'], active=clocks['final']['active'], exposed=trace['exposed'],
                   first_alarm=first, alarm_cause=cause, pre_alarm=trace['pre_alarm'] is not None,
                   pressure_resets=len(checks), pressure_charge=sum(row[5] for row in checks),
                   earliest_pressure=min((row[1] for row in checks), default=None),
                   post_edit_pressure=min((row[1] - edit for row in checks if row[1] >= edit), default=None),
                   raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure'])


def evaluate(identity):
    return list(compare(identity))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, default=2269300)
    cli.add_argument('--draws', type=int, default=24)
    cli.add_argument('--workers', type=int, default=3)
    cli.add_argument('--incident-only', action='store_true')
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    if args.incident_only:
        incident = disclosed.tasks.PIGMENT, 'aliased', 2268465
        write_csv(args.output, list(compare(incident, disclosed.study.NAMESPACE)))
    else:
        roster = ((family, law, draw) for family, draw in
                  product(FAMILIES, range(args.first_draw, args.first_draw + args.draws))
                  for law in disclosed.regimes(family))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])
