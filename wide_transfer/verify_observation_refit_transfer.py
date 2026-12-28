"""Authenticate the fixed learner and evaluation before family selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import observation_refit_transfer_runner as study
from wide_transfer.verify import ROOT


BASE = 'observation-refit-transfer'
LOCK = ROOT/f'wide_transfer/{BASE}-learner-lock.json'
RESULTS = 'wide_transfer/observation-refit-challenge'
SOURCES = ('WIDE_TRANSFER_OBSERVATION_REFIT_TRANSFER_FREEZE.md', f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
           'wide_transfer/verify_observation_refit_transfer.py', 'wide_transfer/observation_refit_transfer_runner.py',
           'wide_transfer/observation_refit_challenge_development.py', 'wide_transfer/observation_refit_challenge_report.py',
           'wide_transfer/observation_payoff_binding_live_development.py', 'wide_transfer/observation_payoff_binding_development.py',
           'wide_transfer/observation_binding_composition_development.py', 'wide_transfer/observation_binding_live_development.py',
           'wide_transfer/observation_binding_development.py', 'wide_transfer/history_return_live_development.py',
           'wide_transfer/history_return_contrast_development.py', 'wide_transfer/repeated_history_assignment_development.py',
           'wide_transfer/matched_pressure_witness_boundary.py', 'wide_transfer/observed_dynamics_service.py',
           'wide_transfer/public_cue_transfer_evaluation.py', 'wide_transfer/ranking_feature_selection_study.py',
           f'{RESULTS}-engineering.csv', f'{RESULTS}-verification.json', f'{RESULTS}-verdict.json', f'{RESULTS}-arms.csv')


def roster():
    return tuple((name, identity) for name, identity in study.development.live.cases(2290899, 1)
                 if identity[1] in ('observation', 'objective', 'unspecified', 'misdeclared'))


def preceding():
    receipt = read_json(ROOT/f'{RESULTS}-verification.json')
    result = read_json(ROOT/f'{RESULTS}-verdict.json')
    if (receipt['run'] != 49750619270 or receipt['report']['artifact'] != 16976287321
            or receipt['independent_replays'] != dict(engineering_arms=176, scientific_arms=2112, draw_archives=13, report_files=3)
            or not result['treatments'][study.PRIMARY]['passed']
            or receipt['report']['files']['arms.csv'] != file_hash(ROOT/f'{RESULTS}-arms.csv')
            or receipt['report']['files']['verdict.json'] != file_hash(ROOT/f'{RESULTS}-verdict.json')):
        raise ValueError('require a fully authenticated qualifying development comparison')
    return receipt


def manifest():
    return dict(primary=study.PRIMARY, roster=roster(), preceding=preceding(), sources={path:file_hash(ROOT/path) for path in SOURCES})


def verify():
    if read_json(LOCK) != json.loads(json.dumps(manifest())):
        raise ValueError('the frozen learner, evaluator or preceding evidence changed')
    return file_hash(LOCK)


def replay(item):
    name, identity = item
    row = study.compare(import_module(name), identity, study.development.NAMESPACE)
    traces = {arm: sha256(json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
              for arm, trace in row['arms'].items()}
    primary = row['arms'][study.PRIMARY]
    payload = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    return dict(identity=identity, sha256=sha256(payload).hexdigest(), traces=traces, spent=primary['spent'],
                refused=bool(primary.get('refused')))


def authenticate_rows(rows):
    with (ROOT/f'{RESULTS}-engineering.csv').open(newline='', encoding='utf-8') as file:
        index = {(row['family'],row['law'],int(row['draw']),row['arm']):row for row in DictReader(file)}
    if {tuple(row['identity']) for row in rows} != {case for _,case in roster()} or len(rows) != len(roster()):
        raise ValueError('require every registered engineering history')
    for row in rows:
        identity = tuple(row['identity'])
        primary = index[(*identity,study.PRIMARY)]
        if (row['spent'] != int(primary['spent']) or row['refused'] != (primary['refused']=='True') or len(row['sha256'])!=64
                or row['traces'] != {arm:index[(*identity,arm)]['trace_sha256'] for arm in study.ARMS}):
            raise ValueError('the hosted learner must match every frozen engineering service trace')
    if sum(row['refused'] and row['spent']==0 for row in rows)!=2:
        raise ValueError('both unprotected engineering controls must refuse at zero spend')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--seal', action='store_true')
    mode.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
    else:
        seal = verify()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(replay, roster()))
        authenticate_rows(rows)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=seal, primary=study.PRIMARY, preceding=preceding(), replays=rows))
