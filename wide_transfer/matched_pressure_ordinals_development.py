"""Compare pressure spacing while keeping the protected probe sequence fixed."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import clock_pressure_transfer_external as external
from wide_transfer import clock_pressure_transfer_runner as study
from wide_transfer import contextual_delay_transfer_external as disclosed
from wide_transfer import staggered_pressure_clock_development as spacing


NAMESPACE = 'disclosed-pressure-spacing-matched-ordinals'
ARMS = {'paired_common_probe_sequence': 2, 'spread_common_probe_sequence': 1}
FAMILIES = {external.tasks.SAMPLING: external, external.tasks.ELIMINATION: external,
            external.tasks.SPADES: external, disclosed.tasks.PIGMENT: disclosed}
BASE = study.BASE_RENEWAL


class OrdinalPressure(spacing.pressure.Renewal):
    checks = 1

    def probe(self, number, seed):
        if self.uncovered:
            return None, False
        return super().probe(number, seed)

    def watch_type(self, watch):
        inherited, renewal = super().watch_type(watch), self

        class Watch(inherited):
            def __init__(self, *args, **kwargs):
                self.seed = f'{renewal.seed}:cue-lease:{renewal.leases}'
                self.ordinal = 0
                self.policy = None
                self.due = None
                super().__init__(*args, **kwargs)

            def schedule(self):
                self.due = renewal.through + renewal.checks * spacing.INTERVAL

            def alarm(self, candidate, baseline):
                cause = super().alarm(candidate, baseline)
                if cause is not None or not (renewal.uncovered and renewal.probe_pairs and renewal.active):
                    return cause
                if self.policy is not renewal.circuit_policy:
                    self.policy = renewal.circuit_policy
                    self.schedule()
                if renewal.world.spent < self.due:
                    return None
                with patch.multiple(spacing.pressure.circuit_settings, RENEWAL_PERIOD=0, RENEWAL_CHECKS=1):
                    for _ in range(renewal.checks):
                        cause, tested = renewal.test_circuit(self.ordinal, self.seed)
                        self.ordinal += int(tested)
                        if cause is not None or not tested:
                            break
                self.schedule()
                return cause

        return Watch


def monitor(batch):
    def factory(frame, roles):
        parent = BASE(frame, roles)

        class Renewal(OrdinalPressure, parent):
            checks = batch

        return Renewal

    return factory


def compare(identity):
    family, law, draw = identity
    shared = None
    results = []
    for arm, batch in ARMS.items():
        with patch.object(study, 'BASE_RENEWAL', monitor(batch)):
            row, _ = study.run(FAMILIES[family], identity, NAMESPACE, study.FULL)
        trace, = row.pop('arms').values()
        if shared is not None and row != shared:
            raise ValueError('pace the same protected probes on matched worlds and assessment clocks')
        shared = row
        postedit = [(point, cause) for point, cause in trace['alarms'] if point >= row['switch']]
        delay, cause = min(postedit, default=(None, None))
        timely = delay is not None and delay <= row['switch'] + study.RECOVERY_LIMIT and not trace['any_raw_loss']
        checks = trace['sequence_renewals']
        results.append(dict(family=family, law=law, draw=draw, arm=arm,
                            timely=timely, alarm_cause=cause, alarm_delay=None if delay is None else delay - row['switch'],
                            checks=len(checks), pressure_charge=sum(check[5] for check in checks),
                            first_pressure_mode=checks[0][2] if checks else None,
                            cumulative=trace['cumulative_gain'], final=trace['scores']['final']['gain'],
                            exposed=trace['exposed'], raw=trace['any_raw_loss'],
                            paid=trace['paid_loss'], scope=trace['scope_failure']))
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', default=2272800, type=int)
    cli.add_argument('--draws', default=24, type=int)
    cli.add_argument('--workers', default=2, type=int)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    roster = ((family, law, draw) for family, draw in product(FAMILIES, range(args.first_draw, args.first_draw + args.draws))
              for law in FAMILIES[family].regimes(family))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(compare, roster) for row in group])
