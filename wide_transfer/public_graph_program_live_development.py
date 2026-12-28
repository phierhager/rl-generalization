"""Check graph-program acquisition and live repair on disclosed draws."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import public_program_evaluation as study
from wide_transfer import public_spin_structure_engineering as engineering
from wide_transfer import public_targeted_role_external as design


def case(identity):
    family, law, draw = identity
    result = study.compare(design, identity, namespace='disclosed-live-public-graph-program', fragment_transformations=False)
    rows = []
    for arm, record in result['arms'].items():
        repairs = [trial for trial in record['trials'] if trial['start'] >= result['switch'] and trial['approval']]
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, switch=result['switch'], exposed=record['exposed'],
                         initial=record['initial'] is not None, initial_route=record['trials'][0]['route'],
                         early_gain=record['scores']['early']['gain'], final_gain=record['scores']['final']['gain'],
                         final_active=record['scores']['final']['active'], cumulative_gain=record['cumulative_gain'],
                         raw_loss=record['raw_loss'], paid_loss=record['paid_loss'], scope_failure=record['scope_failure'],
                         preview_alarms=sum(cause == 'checked_graph_preview_changed' for _, cause in record['alarms']),
                         alarm=record['alarm'], repairs=len(repairs), repairs_with_codec=sum(bool(t['preview_codecs']) for t in repairs),
                         reused=sum(t['reused'] for t in repairs), fitting_charged=record['trials'][0]['fit_charge']))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    families = (design.tasks.SEPARATOR,)
    laws = (*engineering.ORDINARY, *engineering.ADVERSE)
    if args.smoke:
        roster = product(families, laws, range(2087990, 2087991))
    else:
        roster = (*product(families, laws, range(2088000, 2088016)),
                  *product((design.tasks.FLUORESCENCE, design.tasks.PLASTIC, design.tasks.WINDING),
                           ('stationary', 'observation'), range(2088016, 2088020)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for cases in pool.map(case, roster, chunksize=2) for row in cases])
