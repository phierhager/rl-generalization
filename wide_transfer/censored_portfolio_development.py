"""Add verified censoring and checked rebinds behind the archived portfolio."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import censored_reply_archive_development as archive
from wide_transfer import censored_reply_service_development as timing


REFERENCE, FRESH, REBIND = ARMS = 'existing_archived_portfolio', 'completed_reply_windows', 'completed_windows_with_rebind'
NAMESPACE = 'disclosed-archived-portfolio-with-completed-windows'
PANELS = timing.portfolio.PANELS


def run(design, identity, arm, namespace=NAMESPACE):
    telemetry = dict(quick_attempts=0, rebound=0, quick_charge=0)
    handler = partial(archive.reconsider, telemetry=telemetry) if arm == REBIND else archive.BASE_RECONSIDER
    variant = timing.REFERENCE if arm == REFERENCE else timing.reader.PRIMARY
    with patch.object(timing, 'reconsider', handler):
        record, fitted = timing.run(design, identity, variant, portfolio_arm=timing.portfolio.ARCHIVE, namespace=namespace)
    trace, = record['arms'].values()
    if not trace.get('refused'):
        trace['completed_window_replies'] = dict(fitted, **telemetry)
    return record


def compare(identity):
    family, law, draw = identity
    output, header, control = [], None, None
    for arm in ARMS:
        result = run(PANELS[family], identity, arm)
        trace, = result.pop('arms').values()
        counters = trace.pop('completed_window_replies', {})
        if header is None:
            header, control = result, trace
        elif header != result:
            raise ValueError('compare completed windows on matched world and edit clocks')
        row = dict(family=family, law=law, draw=draw, arm=arm, same=trace == control, **counters)
        if trace.get('refused'):
            output.append(dict(row, refused=True, spent=trace['spent']))
            continue
        clocks = trace['scores']
        output.append(dict(row, early=clocks['early']['gain'], final=clocks['final']['gain'],
                           cumulative=trace['cumulative_gain'], active=clocks['final']['active'],
                           raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure']))
    return output


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=2)
    cli.add_argument('--families', nargs='+', default=(*timing.reader.disclosed.NOMINATIONS,
                                                      timing.reader.prior.parity.tasks.REPORTS,
                                                      timing.reader.disclosed.REFUSAL))
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = ((family, law, draw) for family, draw in product(args.families, range(args.first_draw, args.first_draw + args.draws))
             for law in PANELS[family].regimes(family))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])
