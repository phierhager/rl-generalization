"""Authenticate the live report-group learner before choosing new family mechanisms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import live_report_group_development as development
from wide_transfer import live_report_group_runner as runner
from wide_transfer import observed_report_query_report as preceding
from wide_transfer import observation_live_credit_transfer_external as prior
from wide_transfer.verify import ROOT


BASE = 'live-report-group'
LOCK = ROOT/f'wide_transfer/{BASE}-learner-lock.json'
FIXTURE = ROOT/f'wide_transfer/{BASE}-engineering.csv'
SOURCES = ('WIDE_TRANSFER_LIVE_REPORT_GROUP_FREEZE.md', f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
           FIXTURE.relative_to(ROOT).as_posix(), 'wide_transfer/live_report_group_development.py',
           'wide_transfer/live_report_group_runner.py', 'wide_transfer/verify_live_report_group.py',
           'wide_transfer/observed_report_structure.py', 'wide_transfer/observed_report_structure_development.py',
           'wide_transfer/observation_live_credit_development.py', 'wide_transfer/observation_binding_live_development.py',
           'wide_transfer/observation_payoff_binding_live_development.py',
           'wide_transfer/observed-report-query-development-verification.json',
           'wide_transfer/observation-live-credit-transfer-external-verification.json')


def manifest():
    rows = read_csv(FIXTURE)
    primary = [row for row in rows if row['arm'] == runner.PRIMARY]
    cases = len(tuple(development.engineering()))
    if (len(primary)!=cases or len(rows)!=cases*len(runner.ARMS)
            or not any(int(row['new_group_approvals'] or 0) for row in primary)
            or any(row['paid'] == 'True' or row['scope'] == 'True' for row in rows)
            or sum(row['refused'] == 'True' for row in primary) != 6
            or any(row['refused']=='True' and row['spent']!='0' for row in rows)):
        raise ValueError('the disclosed fixture must exercise a checked group repair and zero-spend refusal')
    return dict(primary=runner.PRIMARY, engineering=development.ENGINEERING, held_out_draws=list(runner.DRAWS),
                preceding=preceding.lock(), prior_live=prior.lock(), sources={name:file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen live learner, evaluation or engineering fixture changed')
    return file_hash(LOCK)


def hosted(output, workers):
    signature = lock()
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(development.evaluate, development.engineering()) for row in batch]
    fixture = output/'engineering.csv'
    write_csv(fixture, rows)
    if fixture.read_bytes() != FIXTURE.read_bytes():
        raise ValueError('the hosted learner must reproduce all matched engineering traces')
    write_json(output/'learner.json', dict(learner=signature, primary=runner.PRIMARY, engineering_sha256=file_hash(fixture),
                                          histories=len(tuple(development.engineering())), arm_records=len(rows)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    options = cli.add_mutually_exclusive_group(required=True)
    options.add_argument('--seal', action='store_true')
    options.add_argument('--output', type=Path)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    if args.seal:
        write_json(LOCK,manifest())
        print(lock())
    else:
        hosted(args.output,args.workers)
