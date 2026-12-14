"""Evaluate live repair of decisions fitted from terminal fragment credit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import aggregate_fragment_credit as fragments
from wide_transfer import aggregate_fragment_service as service
from wide_transfer import cyclic_motion_fast_repair as cycle
from wide_transfer import public_rooted_role_evaluation as study
from wide_transfer import public_spin_structure_engineering as engineering
from wide_transfer import public_targeted_role_external as design


METHODS = (('cyclic', cycle.run, study.PRIMARY), ('fragment_cold', service.run, study.COLD),
           ('fragment_archive', service.run, study.WARM), ('fragment_watch', service.run, study.PRIMARY))


def compare(identity):
    family, law, draw = identity
    seed = f'disclosed-live-aggregate-fragments:{family}:{draw}'
    time = Random(f'{seed}:clocks')
    change = time.randint(*study.live.EDIT)
    clocks = dict(early=change + time.randint(*study.live.EARLY), sampled=change + time.randint(*study.live.LATE),
                  final=change + study.live.WIDTH)
    width = design.ceiling(family, law) - design.FAMILIES[family].baseline
    first, rows = None, []
    for arm, runtime, mode in METHODS:
        with patch.object(study.method, 'run', partial(runtime, motion_watch=True)):
            history = study.collect(design, family, law, change, seed, mode)
        if arm != 'cyclic':
            if first is not None and first != history['attempts'][:1]:
                raise ValueError('fragment repair variants must share the first fitted policy and audit')
            first = history['attempts'][:1]
        with patch.object(study.original.original.method, 'restore', service.restore):
            result = study.summarize(design, family, law, seed, history, change, clocks, width)
        repairs = [attempt for attempt in history['attempts'] if attempt['start'] >= change and attempt['approved']]
        reused = sum(attempt['fitted'].get('fragment_archive', False) for attempt in repairs)
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, switch=change, exposed=result['exposed'],
                         raw_loss=result['raw_loss'], paid_loss=result['paid_loss'], scope_failure=result['scope_failure'],
                         initial=result['initial'] is not None, route=history['attempts'][0]['fitted'].get('route'),
                         early_gain=result['scores']['early']['gain'], final_gain=result['scores']['final']['gain'],
                         final_active=result['scores']['final']['active'], cumulative_gain=result['cumulative_gain'],
                         alarm=result['alarm'], fragment_alarms=sum(cause == 'checked_fragment_cue_changed'
                                                                   for _, cause in result['alarms']),
                         repair_clock=repairs[0]['finish'] if repairs else None, repairs=len(repairs), reuse=reused,
                         fragment_repairs=sum(item['fitted'].get('route') == fragments.TAG for item in repairs)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    laws = (*engineering.ORDINARY, *engineering.ADVERSE)
    if args.smoke:
        roster = product((design.tasks.PLASTIC,), laws, range(2087919, 2087920))
    else:
        roster = (*product((design.tasks.PLASTIC,), laws, range(2087920, 2087936)),
                  *product((design.tasks.FLUORESCENCE, design.tasks.WINDING, design.tasks.SEPARATOR),
                           ('stationary', 'observation'), range(2087936, 2087940)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for cases in pool.map(compare, roster, chunksize=2) for row in cases])
