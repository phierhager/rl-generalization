"""Check packed archive previews on fresh disclosed objective-edit engineering draws."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import delayed_motion_live_study as study
from wide_transfer.live_terminal_repair_study import WIDTH
from wide_transfer import packed_motion_recheck as packed


def score(row, arm):
    active = row['arms'][study.PRIMARY]
    recovered = next((trial for trial in active['trials'] if trial['clock_motion_approval']
                      and row['switch'] <= trial['start'] and trial['finish'] <= row['clocks']['final']), None)
    return dict(family=row['family'], draw=row['draw'], arm=arm,
                early=active['scores']['early']['gain'], final=active['scores']['final']['gain'],
                cumulative=active['cumulative_gain'], reused=recovered is not None and
                recovered['clock_motion_status'] == 'rechecked',
                clipped_time=recovered['finish'] - row['switch'] if recovered else WIDTH,
                raw_loss=active['any_raw_loss'], paid_loss=active['paid_loss'], scope_failure=active['scope_failure'])


def compare(identity):
    before = study.case(identity)
    with patch.object(study.learner, 'run', packed.run):
        after = study.case(identity)
    if (before['switch'], before['clocks'], before['arms'][study.PRIMARY]['trials'][0]) != (
            after['switch'], after['clocks'], after['arms'][study.PRIMARY]['trials'][0]):
        raise ValueError('the two previews must share the pre-edit policy and assessment clocks')
    return score(before, 'fixed_windows'), score(after, 'packed_windows')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    jobs = [(family, 'objective', draw) for family, draw in
            product((study.SHEAR, study.EMITTER), range(2220400, 2220408))]
    with ProcessPoolExecutor(max_workers=6) as workers:
        write_csv(args.output, [row for comparison in workers.map(compare, jobs) for row in comparison])
