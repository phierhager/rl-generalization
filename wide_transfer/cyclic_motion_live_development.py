"""Compare chart repair and monitoring after concealed arbitrary-time changes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import cyclic_motion as motion
from wide_transfer import cyclic_motion_service as cycle
from wide_transfer import public_rooted_role_evaluation as study
from wide_transfer import public_spin_structure_engineering as engineering
from wide_transfer import public_targeted_role_external as design


ARMS = ('rooted', 'cyclic_cold', 'cyclic_archive', 'cyclic_renew', 'cyclic_watch')
MODES = (study.PRIMARY, study.COLD, study.WARM, study.PRIMARY, study.PRIMARY)


def compare(identity):
    family, law, draw = identity
    seed = f'disclosed-live-cyclic-motion:{family}:{draw}'
    clock = Random(f'{seed}:clocks')
    change = clock.randint(*study.live.EDIT)
    clocks = dict(early=change + clock.randint(*study.live.EARLY), sampled=change + clock.randint(*study.live.LATE),
                  final=change + study.live.WIDTH)
    width = design.ceiling(family, law) - design.FAMILIES[family].baseline
    initial = None
    rows = []
    for arm, mode in zip(ARMS, MODES, strict=True):
        runtime = study.method.run if arm == 'rooted' else partial(cycle.run, motion_watch=arm == 'cyclic_watch')
        with patch.object(study.method, 'run', runtime):
            history = study.collect(design, family, law, change, seed, mode)
        with patch.object(study.original.original.method, 'restore', cycle.restore):
            result = study.summarize(design, family, law, seed, history, change, clocks, width)
        if arm != 'rooted':
            if initial is not None and initial != history['attempts'][:1]:
                raise ValueError('all cyclic arms must share the first fit and independent admission')
            initial = history['attempts'][:1]
        attempts = history['attempts']
        repairs = [item for item in attempts if item['start'] >= change and item['approved']]
        chart_repairs = sum(item['fitted'].get('cycle_archive') == 'retained_chart' for item in repairs)
        excursion_repairs = sum(item['fitted'].get('cycle_archive') == 'retained_excursion' for item in repairs)
        metrics = dict(family=family, law=law, draw=draw, arm=arm, switch=change, exposed=result['exposed'],
                       raw_loss=result['raw_loss'], paid_loss=result['paid_loss'], scope_failure=result['scope_failure'],
                       initial=attempts[0]['approved'], initial_route=attempts[0]['fitted'].get('route'),
                       early_gain=result['scores']['early']['gain'], final_gain=result['scores']['final']['gain'],
                       final_active=result['scores']['final']['active'], cumulative_gain=result['cumulative_gain'],
                       raw_alarm=result['alarm'], chart_alarms=sum(cause == 'checked_circular_motion_changed'
                                                                 for _, cause in result['alarms']),
                       repair_clock=repairs[0]['finish'] if repairs else None, repairs=len(repairs),
                       chart_repairs=chart_repairs, excursion_repairs=excursion_repairs,
                       cycle_repairs=sum(item['fitted'].get('route') == motion.TAG for item in repairs))
        rows.append(metrics)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    winding = (design.tasks.WINDING,)
    laws = (*engineering.ORDINARY, *engineering.ADVERSE)
    if args.smoke:
        roster = product(winding, laws, range(2087730, 2087731))
    else:
        roster = (*product(winding, laws, range(2087740, 2087756)),
                  *product((design.tasks.PLASTIC, design.tasks.FLUORESCENCE), ('stationary', 'observation'),
                           range(2087756, 2087760)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for rows in pool.map(compare, roster, chunksize=2) for row in rows])
