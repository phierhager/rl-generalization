"""Check metered admission, monitoring, and repair for the two matched forecast arms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_json
from wide_transfer import composable_effect_portfolio as portfolio
from wide_transfer import live_readout_commitments as learner
from wide_transfer import readout_response_window_external_panel as known
from wide_transfer import readout_response_window_study as assessment
from wide_transfer.readout_commitment_search_development import FAMILIES, LAWS


NAMESPACE = 'disclosed-live-readout-commitments'
DRAWS = tuple(range(1978150, 1978154))
PANEL = assessment.Evaluation(NAMESPACE, known.FAMILIES, known.regimes, known.Episodes,
                              known.reference, known.witness, known.floor, known.raw_return,
                              known.ceiling, nominations=known.NOMINATIONS)


def comparison():
    return patch.multiple(portfolio, ARMS=learner.ARMS, MARKERS=dict.fromkeys(learner.ARMS),
                          CONTROL=learner.CONTROL, PRIMARY=learner.PRIMARY, run=learner.run,
                          control=learner.control)


def case(identity):
    task, law, draw = identity
    family = FAMILIES[task]
    with patch.object(assessment, 'comparison', comparison):
        row = PANEL.case(family, law, draw)
    arms = {}
    for arm, ledger in row['arms'].items():
        attempts = []
        for attempt in ledger['receipt']['attempts']:
            fitted = attempt['fitted']
            evidence = fitted.get('compact', {})
            attempts.append(dict(start=attempt['start'], finish=attempt['finish'], approved=attempt['approved'],
                                 status=attempt['audit']['status'], bank=evidence.get('candidates', 0),
                                 source_status=evidence.get('status'), fits=len(evidence.get('receipts', ())),
                                 timing=fitted.get('timing_status'), exchange=fitted.get('exchange_used', False)))
        floor = row['baseline']['value']
        width = row['ceiling']-floor
        arms[arm] = dict(attempts=attempts, alarms=ledger['alarms'], raw_losses=ledger['raw_losses'],
                         live_losses=ledger['live_losses'], paid_losses=ledger['paid'],
                         gain={phase:(item['offered_value']-floor)/width for phase,item in ledger['scores'].items()},
                         guarded_gain={phase:(item['guarded']['value']-floor)/width
                                       for phase,item in ledger['scores'].items()},
                         operation={phase:item['operation'] for phase,item in ledger['scores'].items()},
                         harm={phase:item['offered_harm'] for phase,item in ledger['scores'].items()},
                         retained={phase:item['window_retained'] for phase,item in ledger['scores'].items()})
    return dict(task=task, family=family, law=law, draw=draw, switch=row['switch'], arms=arms)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_json(args.output, list(pool.map(case, product(FAMILIES, LAWS, DRAWS))))
