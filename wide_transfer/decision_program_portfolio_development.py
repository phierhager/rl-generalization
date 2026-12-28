"""Test the same shared acquisition pipeline across eight disclosed mechanisms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import decision_program_portfolio as current
from wide_transfer import public_graph_program_service as predecessor
from wide_transfer import public_program_evaluation as study
from wide_transfer import public_rooted_role_external as rooted
from wide_transfer import public_spin_structure_engineering as engineering
from wide_transfer import public_targeted_role_external as targeted


PANELS = rooted, targeted


def collect(panel, family, law, switch, seed, arm, *, fragment_transformations):
    if not fragment_transformations:
        raise ValueError('both portfolios require the checked fragment transformations')
    if arm == study.REFERENCE:
        runtime = partial(predecessor.run_checked, motion_watch=True)
        setting = study.original.PRIMARY
    else:
        runtime = partial(current.run, motion_watch=arm == study.PRIMARY, probe_pairs=arm == study.PRIMARY)
        setting = study.original.ARMS[study.ARMS.index(arm)]
    with patch.object(study.original.method, 'run', runtime):
        return study.PREVIOUS_COLLECT(panel, family, law, switch, seed, setting)


def case(identity):
    panel, family, law, draw = identity
    with patch.object(study, 'collect', collect), patch.object(study.method, 'restore', current.restore):
        result = study.compare(PANELS[panel], (family, law, draw), namespace='disclosed-shared-program-evidence')
    records = []
    for arm, item in result['arms'].items():
        approvals = [trial for trial in item['trials'] if trial['start'] >= result['switch'] and trial['approval']]
        alarms = [time - result['switch'] for time, cause in item['alarms'] if cause == 'command_pair_pressure_loss']
        records.append(dict(family=family, law=law, draw=draw, arm=arm, initial_route=item['trials'][0]['route'],
                            initially_approved=item['initial'] is not None, early_gain=item['scores']['early']['gain'],
                            final_gain=item['scores']['final']['gain'], cumulative_gain=item['cumulative_gain'],
                            final_active=item['scores']['final']['active'], exposed=item['exposed'],
                            raw_loss=item['any_raw_loss'], paid_loss=item['paid_loss'], scope_failure=item['scope_failure'],
                            clock_alarms=sum(cause == 'checked_compiled_clock_changed' for _, cause in item['alarms']),
                            pressure_alarm=min(alarms, default=None), repairs=len(approvals),
                            reused=sum(trial['reused'] for trial in approvals),
                            delay=min((trial['finish'] - result['switch'] for trial in approvals), default=None)))
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    laws = ('stationary', 'observation') if args.smoke else (*engineering.ORDINARY, *engineering.ADVERSE)
    draws = range(2089960, 2089961) if args.smoke else range(2090000, 2090008)
    roster = [(panel, family, law, draw) for panel, design in enumerate(PANELS)
              for family, law, draw in product(design.NOMINATIONS, laws, draws)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for cases in pool.map(case, roster, chunksize=2) for row in cases])
