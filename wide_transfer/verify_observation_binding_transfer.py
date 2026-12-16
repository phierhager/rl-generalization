"""Authenticate the service and evaluation seal before selecting new decision processes."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import observation_binding_transfer_runner as study
from wide_transfer import verify_live_observation_binding as verified
from wide_transfer.verify import ROOT


BASE = 'observation-binding-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
RESULTS = 'wide_transfer/observation-binding-live-development'
SOURCES = ('WIDE_TRANSFER_OBSERVATION_BINDING_TRANSFER_FREEZE.md', f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
           'wide_transfer/verify_observation_binding_transfer.py', 'wide_transfer/observation_binding_transfer_runner.py',
           'wide_transfer/observation_binding_live_development.py', 'wide_transfer/observation_binding_development.py',
           'wide_transfer/history_return_live_development.py', 'wide_transfer/matched_pressure_witness_boundary.py',
           'wide_transfer/observed_dynamics_service.py', 'wide_transfer/public_cue_transfer_evaluation.py',
           'wide_transfer/ranking_feature_selection_study.py', 'wide_transfer/verify_live_observation_binding.py',
           f'{RESULTS}-verification.json', f'{RESULTS}-verdict.json', f'{RESULTS}-outcomes.csv',
           f'{RESULTS}-signed-sources.csv')


def roster():
    return tuple((name, identity) for name, identity in study.development.binding.cases(verified.ENGINEERING, 1)
                 if identity[1] in ('observation', 'objective', 'unspecified', 'misdeclared'))


def preceding():
    receipt = read_json(ROOT / f'{RESULTS}-verification.json')
    verdict = read_json(ROOT / f'{RESULTS}-verdict.json')
    if (receipt['registration'] != verified.verify() or receipt['run'] != 49735145501 or receipt['report'] != 16970641031
            or not verdict['passed'] or (receipt['independent_arms'], receipt['byte_exact']) != (1056, 1056)
            or receipt['source_archives'] != 9 or receipt['outcomes_sha256'] != file_hash(ROOT / f'{RESULTS}-outcomes.csv')):
        raise ValueError('require the independently authenticated live development improvement')
    return receipt


def manifest():
    return dict(preceding=preceding(), sources={source: file_hash(ROOT / source) for source in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen learner, evaluator or preceding evidence changed')
    return file_hash(LOCK)


def replay(case):
    name, identity = case
    row = study.compare(import_module(name), identity, study.development.NAMESPACE)
    trace = row['arms'][study.CHECK]
    refused = bool(trace.get('refused'))
    bound = {event['start'] for event in trace.get('binding_events', ()) if event['mode'] == 'bound' and event['accepted']}
    approved = [trial for trial in trace.get('trials', ()) if trial['approval'] and trial['start'] in bound]
    wire = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    return dict(identity=identity, sha256=sha256(wire).hexdigest(), refused=refused,
                spent=trace['spent'], bound_approved=len(approved), arms=len(row['arms']))


def authenticate_rows(rows):
    if (len(rows) != len(roster()) or {tuple(row['identity']) for row in rows} != {identity for _, identity in roster()}
            or len({row['identity'][0] for row in rows if row['bound_approved']}) < 2
            or sum(row['refused'] and row['spent'] == 0 for row in rows) != 2
            or any(row['arms'] != len(study.ARMS) or len(row['sha256']) != 64 for row in rows)):
        raise ValueError('exercise full live histories, approved repairs in two families and zero-spend refusals')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument('--seal', action='store_true')
    operation.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
    else:
        sealed = verify()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(replay, roster()))
        authenticate_rows(rows)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=sealed, preceding=preceding(), replays=rows))
