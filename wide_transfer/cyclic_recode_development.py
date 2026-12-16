"""Check whether retiring invalid chart evidence sooner saves repair time."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import cyclic_motion_fast_repair as accelerated
from wide_transfer import cyclic_motion_service as cycle
from wide_transfer import public_rooted_role_evaluation as study
from wide_transfer import public_targeted_role_external as design


def compare(identity):
    family, law, draw = identity
    seed = f'disclosed-checked-circular-recoding:{family}:{draw}'
    time = Random(f'{seed}:clocks')
    change = time.randint(*study.live.EDIT)
    clocks = dict(early=change + time.randint(*study.live.EARLY), sampled=change + time.randint(*study.live.LATE),
                  final=change + study.live.WIDTH)
    width = design.ceiling(family, law) - design.FAMILIES[family].baseline
    rows = []
    first = None
    for arm, runtime in (('existing', cycle.run), ('short_recode', accelerated.run)):
        with patch.object(study.method, 'run', partial(runtime, motion_watch=True)):
            history = study.collect(design, family, law, change, seed, study.PRIMARY)
        if first is not None and history['attempts'][:1] != first:
            raise ValueError('recoding arms must use the same initial evidence and decisions')
        first = history['attempts'][:1]
        with patch.object(study.original.original.method, 'restore', cycle.restore):
            result = study.summarize(design, family, law, seed, history, change, clocks, width)
        repairs = [attempt for attempt in history['attempts'] if attempt['start'] >= change and attempt['approved']]
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, switch=change, early_clock=clocks['early'],
                         early_gain=result['scores']['early']['gain'], final_gain=result['scores']['final']['gain'],
                         cumulative_gain=result['cumulative_gain'], raw_loss=result['raw_loss'], paid_loss=result['paid_loss'],
                         alarm=result['alarm'], exposed=result['exposed'], scope_failure=result['scope_failure'],
                         repair_clock=repairs[0]['finish'] if repairs else None, repairs=len(repairs),
                         early_cycle=sum(bool(attempt['fitted'].get('early_cycle')) for attempt in repairs)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    winding = (design.tasks.WINDING,)
    roster = (*product(winding, ('observation',), range(2087780, 2087796)),
              *product(winding, ('stationary', 'dynamics', 'objective', 'actions', 'aliased', 'misdirected'),
                       range(2087796, 2087804)),
              *product((design.tasks.FLUORESCENCE, design.tasks.PLASTIC), ('observation',), range(2087804, 2087808)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(compare, roster, chunksize=2) for row in batch])
