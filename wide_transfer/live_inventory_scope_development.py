"""Replay frozen inventory offers on further disclosed procurement histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
import json

from confirmatory.study import write_json
from wide_transfer import live_action_history_scope_transfer_external as panel
from wide_transfer.live_action_history_scope_transfer_external_tasks import BUNDLES
from wide_transfer.live_checked_inventory_scope_runner import collect

ARMS=('prior','inventory_scope_active','inventory_scope_archive','inventory_raw_reassigned','inventory_scope_reassigned')
LAWS=('stationary','objective','observation','actions','dynamics','aliased','misdirected')


def evaluate(case):
    law,draw=case
    digest, rows = None,[]
    for arm in ARMS:
        header, trace = collect(panel,(BUNDLES,law,draw),arm)
        if digest is not None and header != digest:
            raise ValueError('every arm must share the concealed arbitrary edit and certified scope')
        digest = header
        payload=json.dumps(trace,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        chosen={event['start'] for event in trace['binding_events'] if event.get('inventory_nominated')}
        approvals=[trial for trial in trace['trials'] if trial['start'] in chosen and trial['approval']]
        rows.append(dict(law=law,draw=draw,arm=arm,hash=sha256(payload).hexdigest(),
                         switch=header['switch'],offers=trace.get('inventory_offers'),
                         gain={clock:value['gain'] for clock,value in trace['scores'].items()},
                         assessment_active={clock:value['active'] for clock,value in trace['scores'].items()},
                         assessment_loss={clock:value['raw_loss'] for clock,value in trace['scores'].items()},
                         directed=sum(event.get('directed_inventory_trials',0) for event in trace['binding_events']),
                         archive=sum(event.get('reused_inventory_effects',False) for event in trace['binding_events']),
                         payoff_checks=sum(event.get('inventory_payoff_checks',0) for event in trace['binding_events']),
                         payoff_passes=sum(event.get('inventory_payoff_passes',0) for event in trace['binding_events']),
                         nominations=len(chosen),admissions=len(approvals),
                         current_admissions=sum(trial['start']>=header['switch'] and bool(trial['repair_challenges'])
                                                for trial in approvals),
                         exposure=trace['exposed'],paid=trace['paid_loss'],
                         scope=trace['scope_failure'],raw=trace['any_raw_loss'],spent=trace['spent']))
    return rows


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw',type=int,required=True)
    cli.add_argument('--draws',type=int,required=True)
    cli.add_argument('--workers',type=int,default=6)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    roster=tuple(product(LAWS,range(args.first_draw,args.first_draw+args.draws)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[row for group in pool.map(evaluate,roster) for row in group]
    write_json(args.output,rows)
