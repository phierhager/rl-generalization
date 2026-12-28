"""Apply the existing protected circuit to active controllers without route-specific renewal."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_coherent_opportunity_service as opportunity
from wide_transfer import checked_coherent_window_service as learner
from wide_transfer import coherent_window_transfer_external as disclosed
from wide_transfer import uncovered_route_pressure_service as monitor_service


BASE_RENEWAL = monitor_service.BASE_RENEWAL
NAMESPACE = 'disclosed-circuit-for-uncovered-active-controller'
FAMILIES = disclosed.tasks.STORAGE, disclosed.tasks.RANK

ARMS = dict(route_specific_circuit=BASE_RENEWAL, circuit_with_fallback=monitor_service.Renewal,
            frequent_fallback_circuit=monitor_service.FastRenewal)


def evaluate(identity, *, monitor, namespace=NAMESPACE):
    with (patch.object(learner.coherent, 'Renewal', monitor),
          patch.object(learner.coherent.development, 'learn', opportunity.learn)):
        return learner.evaluate(disclosed, identity, namespace, signal_fit=learner.timing.train)


def compare(identity, *, include_fast=False):
    rows = []
    for arm, monitor in list(ARMS.items())[:3 if include_fast else 2]:
        result = evaluate(identity, monitor=monitor)
        record, = result['arms'].values()
        alarms = [at for at, cause in record['alarms'] if at >= result['switch'] and cause == 'command_pair_pressure_loss']
        rows.append(dict(learner.window.previous.summarize(identity, arm, result),
                         circuit_alarms=len(alarms), circuit_delay=alarms[0] - result['switch'] if alarms else None,
                         renewal_records=len(record['sequence_renewals']), pre_edit_alarm=record['pre_alarm'] is not None))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--include-fast', action='store_true')
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(FAMILIES, disclosed.regimes(FAMILIES[0]), range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        run = partial(compare, include_fast=args.include_fast)
        write_csv(args.output, [row for group in pool.map(run, cases) for row in group])
