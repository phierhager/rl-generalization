"""Authenticate the live reward-credit learner before selecting new families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from wide_transfer import observation_live_credit_development as development
from wide_transfer import observation_live_credit_runner as runner
from wide_transfer import observation_reward_weighted_report as previous_credit
from wide_transfer.verify import ROOT


BASE = 'observation-live-credit-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.csv'
SOURCES = ('WIDE_TRANSFER_OBSERVATION_LIVE_CREDIT_TRANSFER_FREEZE.md',
           f'.github/workflows/wide-transfer-{BASE}-freeze.yml', FIXTURE.relative_to(ROOT).as_posix(),
           'wide_transfer/observation_live_credit_development.py', 'wide_transfer/observation_live_credit_runner.py',
           'wide_transfer/verify_observation_live_credit_transfer.py',
           'wide_transfer/observation-reward-weighted-development-verification.json',
           'wide_transfer/observation-policy-guided-evidence-development-verification.json',
           'wide_transfer/observation-refit-transfer-external-verification.json')


def roster():
    panel = development.disclosed
    return [(family, law, development.ENGINEERING) for family in panel.FAMILIES for law in panel.regimes(family)]


def manifest():
    engineering = read_csv(FIXTURE)
    primary = [row for row in engineering if row['arm'] == runner.PRIMARY]
    if (len(primary) != len(roster()) or len(engineering) != len(roster()) * len(runner.ARMS)
            or sum(row['refused'] == 'True' and row['spent'] == '0' for row in primary) != 2
            or not any(int(row['postedit_credit_approvals'] or 0) for row in primary)):
        raise ValueError('the engineering fixture must include both zero-spend refusals and a completed credit repair')
    return dict(primary=runner.PRIMARY, engineering=development.ENGINEERING, held_out_draws=list(runner.DRAWS),
                earlier_credit=previous_credit.lock(), prior_live=development.disclosed.lock(),
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the live learner, evaluation or engineering fixture changed')
    return file_hash(LOCK)


def hosted(output, workers):
    frozen = lock()
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(development.evaluate, roster()) for row in batch]
    fixture = output / 'engineering.csv'
    write_csv(fixture, rows)
    if fixture.read_bytes() != FIXTURE.read_bytes():
        raise ValueError('the hosted learner must reproduce the original matched service traces')
    write_json(output / 'learner.json', dict(learner=frozen, primary=runner.PRIMARY, engineering_sha256=file_hash(fixture),
               histories=len(roster()), arm_records=len(rows)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    options = cli.add_mutually_exclusive_group(required=True)
    options.add_argument('--seal', action='store_true')
    options.add_argument('--output', type=Path)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
        print(lock())
    else:
        hosted(args.output, args.workers)
