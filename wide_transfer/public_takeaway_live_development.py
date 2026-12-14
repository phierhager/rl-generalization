"""Compare exact-policy renewal with command-pair probes in disclosed live Nim."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import public_rooted_role_evaluation as study
from wide_transfer import public_rooted_role_external as design
from wide_transfer import public_spin_structure_engineering as engineering
from wide_transfer import public_takeaway_service as service


ORIGINAL_COLLECT = study.collect


def collect(panel, family, law, switch, seed, arm):
    def runtime(*args, **settings):
        settings['renew'] = arm in (study.WARM, study.PRIMARY)
        return service.run(*args, probe_pairs=arm == study.PRIMARY, **settings)

    with patch.object(study.method, 'run', runtime):
        return ORIGINAL_COLLECT(panel, family, law, switch, seed, arm)


def case(identity):
    family, law, draw = identity
    with patch.object(study, 'collect', collect), patch.object(study.method, 'restore', service.restore):
        result = study.compare(design, identity, namespace='disclosed-live-takeaway-command-coverage')
    rows = []
    for arm, value in result['arms'].items():
        losses = [time for time, cause in value['alarms'] if cause == 'command_pair_pressure_loss']
        repairs = [trial for trial in value['trials'] if trial['start'] >= result['switch'] and trial['approval']]
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, switch=result['switch'],
                         initial_route=value['trials'][0]['route'], initial=value['initial'] is not None,
                         exposed=value['exposed'], early_gain=value['scores']['early']['gain'],
                         final_gain=value['scores']['final']['gain'], final_active=value['scores']['final']['active'],
                         cumulative_gain=value['cumulative_gain'], ordinary_raw_loss=value['any_raw_loss'],
                         paid_loss=value['paid_loss'], scope_failure=value['scope_failure'],
                         first_circuit_alarm=min(losses) - result['switch'] if losses else None,
                         renewed_pressure=len(value['sequence_renewals']), repair_reuse=sum(trial['reused'] for trial in repairs),
                         recertification_delay=min((trial['finish'] - result['switch'] for trial in repairs), default=None)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    laws = ('stationary', 'observation', 'aliased', 'misdirected') if args.smoke else (*engineering.ORDINARY, *engineering.ADVERSE)
    draws = range(2089840, 2089841) if args.smoke else range(2089850, 2089866)
    roster = product((design.tasks.NIM,), laws, draws)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for cases in pool.map(case, roster, chunksize=2) for row in cases])
