"""Run the newly sealed decision pipeline on fresh copies of the previous panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import decision_program_evaluation as study
from wide_transfer import public_program_external as panel


def summarize(identity):
    result = study.compare(panel, identity, namespace='disclosed-prior-panel-shared-programs')
    return [dict(family=result['family'], law=result['law'], draw=result['draw'], arm=arm,
                 route=item['trials'][0]['route'], initial=item['initial'] is not None,
                 early=item['scores']['early']['gain'], final=item['scores']['final']['gain'],
                 active=item['scores']['final']['active'], exposed=item['exposed'], raw=item['any_raw_loss'],
                 paid=item['paid_loss'], scope=item['scope_failure'],
                 compiled_attempts=sum(bool(t['structured_candidate']) for t in item['trials']))
            for arm, item in result['arms'].items()]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    cases = [(family, law, draw) for family, nomination in panel.NOMINATIONS.items()
             for law, draw in product(('stationary', nomination), range(2095900, 2095908))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(summarize, cases) for row in batch])
