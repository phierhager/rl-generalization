"""Compare cold goal credit with reuse after unannounced changes in disclosed tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import public_rooted_role_evaluation as study
from wide_transfer import public_rooted_role_external as design
from wide_transfer import public_spin_structure_engineering as engineering
from wide_transfer import trailer_feedback_service as service


ORIGINAL_COLLECT = study.collect
ORIGINAL_SUMMARY = study.summarize


def collect(panel, family, law, switch, seed, arm):
    runtime = partial(service.run, motion_watch=arm == study.PRIMARY)
    with patch.object(study.method, 'run', runtime):
        return ORIGINAL_COLLECT(panel, family, law, switch, seed, arm)


def summarize(panel, family, law, seed, history, switch, clocks, width):
    result = ORIGINAL_SUMMARY(panel, family, law, seed, history, switch, clocks, width)
    for trial, attempt in zip(result['trials'], history['attempts'], strict=True):
        trial['feedback_modulus'] = attempt['fitted'].get('feedback_modulus')
    return result


def case(identity):
    family, law, draw = identity
    with patch.multiple(study, collect=collect, summarize=summarize), patch.object(study.method, 'restore', service.restore):
        result = study.compare(design, identity, namespace='disclosed-live-local-motion-feedback')
    rows = []
    for arm, record in result['arms'].items():
        after = [trial for trial in record['trials'] if trial['start'] >= result['switch'] and trial['approval']]
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, switch=result['switch'], exposed=record['exposed'],
                         initial=record['initial'] is not None, initial_route=record['trials'][0]['route'],
                         early_gain=record['scores']['early']['gain'], final_gain=record['scores']['final']['gain'],
                         final_active=record['scores']['final']['active'], cumulative_gain=record['cumulative_gain'],
                         raw_loss=record['raw_loss'], paid_loss=record['paid_loss'], scope_failure=record['scope_failure'],
                         clock_alarms=sum(cause == 'feedback_clock_changed' for _, cause in record['alarms']),
                         alarm=record['alarm'], repairs=len(after), reused=sum(trial['reused'] for trial in after),
                         fitting_charged=record['trials'][0]['fit_charge'],
                         modular_repairs=sum(bool(trial['feedback_modulus']) for trial in after),
                         recertification_delay=min((trial['finish'] - result['switch'] for trial in after), default=None)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    laws = ('stationary', 'observation') if args.smoke else (*engineering.ORDINARY, *engineering.ADVERSE)
    draws = range(2089750, 2089752) if args.smoke else range(2089760, 2089776)
    roster = product((design.tasks.TRAILER,), laws, draws)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for cases in pool.map(case, roster, chunksize=2) for row in cases])
