"""Check whether the previously sealed readout learner complements motion inference."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from wide_transfer import interventional_motion_external_panel as tasks
from wide_transfer import renewal_readout_transfer as renewal


NAMESPACE = 'disclosed-motion-witness-readout-diagnostic'
DRAWS = (1956100, 1956101)
PANEL = renewal.Evaluation(NAMESPACE, tasks.FAMILIES, tasks.regimes, tasks.Episodes, tasks.reference, tasks.witness,
                           tasks.floor, tasks.raw_return, tasks.ceiling,
                           memory_family=tasks.MEMORY_FAMILY, nominations=tasks.NOMINATIONS)


def examine(identity):
    family, law, draw = identity
    row = PANEL.case(*identity)
    renewal.validate(PANEL, row, identity)
    reference = row['baseline']['value']
    width = row['ceiling']-reference
    values = {}
    for arm, ledger in row['arms'].items():
        attempts = ledger['receipt']['attempts']
        fitted = attempts[0]['fitted']
        values[arm] = dict(gain={phase: (score['offered_value']-reference)/width for phase, score in ledger['scores'].items()},
            alarms=ledger['alarms'], hazards=ledger['live_losses'], paid=ledger['paid'],
            admitted=[attempt['rules'][0][0][0] for attempt in attempts if attempt['approved']],
            roles=fitted.get('readout_roles'), validated=fitted.get('readout_validated'), repeated=fitted.get('renewed_scope'))
    return dict(family=family, law=law, draw=draw, values=values)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    cases = [(family, law, draw) for family, nominated in tasks.NOMINATIONS.items()
             for law in ('stationary', nominated) for draw in DRAWS]
    with ProcessPoolExecutor(max_workers=2) as pool, args.output.open('w', encoding='utf-8') as output:
        for result in pool.map(examine, cases):
            print(json.dumps(result, sort_keys=True), file=output)
