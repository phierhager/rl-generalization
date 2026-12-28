"""Compare paired and staggered circuit resets at the same nominal check intensity."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import uncovered_route_pressure_development as development
from wide_transfer import uncovered_route_pressure_service as pressure


NAMESPACE = 'disclosed-staggered-pressure-clock'
INTERVAL = pressure.circuit_settings.RENEWAL_PERIOD // pressure.circuit_settings.RENEWAL_CHECKS


class Staggered(pressure.Renewal):
    randomize = False

    def probe(self, number, seed):
        if self.uncovered:
            return None, False
        return super().probe(number, seed)

    def watch_type(self, watch):
        inherited, renewal = super().watch_type(watch), self

        class Watch(inherited):
            def __init__(self, *args, **kwargs):
                self.seed = f'{renewal.seed}:cue-lease:{renewal.leases}'
                self.gaps = Random(f'{self.seed}:monitor-clock')
                self.ordinal = 0
                self.policy = None
                self.due = None
                super().__init__(*args, **kwargs)

            def schedule(self):
                gap = max(1, round(self.gaps.expovariate(1 / INTERVAL))) if renewal.randomize else INTERVAL
                self.due = renewal.through + gap

            def alarm(self, candidate, baseline):
                cause = super().alarm(candidate, baseline)
                if cause is not None or not (renewal.uncovered and renewal.probe_pairs and renewal.active):
                    return cause
                if self.policy is not renewal.circuit_policy:
                    self.policy = renewal.circuit_policy
                    self.schedule()
                if renewal.world.spent < self.due:
                    return None
                with patch.multiple(pressure.circuit_settings, RENEWAL_PERIOD=0, RENEWAL_CHECKS=1):
                    cause, tested = renewal.test_circuit(self.ordinal, self.seed)
                if tested:
                    self.schedule()
                    self.ordinal += 1
                return cause

        return Watch


class Randomized(Staggered):
    randomize = True


ARMS = {'paired': pressure.Renewal, 'staggered': Staggered, 'randomized': Randomized}


def compare(identity):
    rows = []
    for arm, monitor in ARMS.items():
        case = development.evaluate(identity, monitor=monitor, namespace=NAMESPACE)
        trace, = case['arms'].values()
        checks = trace['sequence_renewals']
        alarms = [point - case['switch'] for point, cause in trace['alarms']
                  if point >= case['switch'] and cause == 'command_pair_pressure_loss']
        rows.append(dict(development.learner.window.previous.summarize(identity, arm, case),
                         circuit_resets=len(checks), circuit_charge=sum(check[5] for check in checks),
                         circuit_seen=bool(alarms), circuit_delay=min(alarms) if alarms else None,
                         pre_alarm=trace['pre_alarm'] is not None))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', required=True, type=int)
    parser.add_argument('--draws', default=8, type=int)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    cohort = product(development.FAMILIES, development.disclosed.regimes(development.FAMILIES[0]),
                     range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cohort) for row in group])


if __name__ == '__main__':
    main()
