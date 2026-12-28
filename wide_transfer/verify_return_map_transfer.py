"""Freeze the return-map comparison on disclosed live histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import pressure_memory_transfer_external as prior
from wide_transfer import return_map_transfer_portfolio as study
from wide_transfer import verify_pressure_memory_transfer as disclosed
from wide_transfer.verify import ROOT


BASE = 'return-map-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
PREVIOUS = 'wide_transfer/pressure-memory-transfer-external-verification.json'
PREVIOUS_LOCK = '469b8b7502fa9be54e6ea5f83f633c7e7474a8f07e03cefd86d7911218d25f83'
NAMESPACE, DRAW = 'disclosed-activity-gated-map-readiness', 2237900
WAVE, NATIVE, FLOW, SEARCH, REFUSAL = (prior.tasks.WAVE, prior.tasks.NATIVE, prior.tasks.FLOW,
                                     prior.tasks.SEARCH, prior.REFUSAL)
FAMILIES = WAVE, NATIVE, FLOW, SEARCH, disclosed.STORAGE, disclosed.disclosed.BEACON, disclosed.RECEIVER
CASES = tuple((family, law, DRAW) for family in FAMILIES for law in prior.regimes(WAVE))
CASES += tuple((WAVE, 'objective', draw) for draw in (DRAW+1, DRAW+2, DRAW+3))
CASES += tuple((REFUSAL, law, DRAW) for law in prior.regimes(REFUSAL))
SOURCES = (
    'WIDE_TRANSFER_RETURN_MAP_FREEZE.md', '.github/workflows/wide-transfer-return-map-freeze.yml',
    'wide_transfer/checked_return_map_development.py', 'wide_transfer/return_occupancy_development.py',
    'wide_transfer/simple_policy_screen_development.py', 'wide_transfer/return_map_transfer_portfolio.py',
    'wide_transfer/return_map_transfer_runner.py', 'wide_transfer/verify_return_map_transfer.py',
    'wide_transfer/checked-return-map-development.csv', 'wide_transfer/return-occupancy-development.csv',
    'wide_transfer/return-occupancy-short-fit.csv', 'wide_transfer/return-occupancy-long-fit.csv',
    'WIDE_TRANSFER_LIVE_RETURN_MAP_DEVELOPMENT.md',
    'wide_transfer/pressure-memory-transfer-external-lock.json', PREVIOUS, f'wide_transfer/{BASE}-disclosed-replays.json',
)


def panel(family):
    return prior if family in prior.FAMILIES else disclosed.panel(family)


def replay(identity):
    result = study.compare(panel(identity[0]), identity, namespace=NAMESPACE)
    records = {}
    for arm, trace in result['arms'].items():
        if identity[0] == REFUSAL:
            if trace != dict(refused=True, spent=0):
                raise ValueError('missing protection must refuse before any paid interaction')
            records[arm] = trace
            continue
        if trace['scope_failure'] or trace['paid_loss']:
            raise ValueError(f'{identity} and {arm} must preserve the protection contract')
        approved = tuple((trial['route'], trial['start'], trial['finish']) for trial in trace['trials'] if trial['approval'])
        records[arm] = dict(approved=approved, raw_loss=trace['any_raw_loss'], alarms=trace['alarms'],
                            gains={phase: score['gain'] for phase, score in trace['scores'].items()},
                            cumulative_gain=trace['cumulative_gain'], gates=trace['return_map_evidence']['activity_gates'],
                            repair=any(route == study.learner.TAG and start >= result['switch'] for route, start, _ in approved),
                            charge=trace['return_map_evidence']['map_charge'])
    payload = json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return dict(identity=identity, sha256=sha256(payload).hexdigest(), arms=records)


def check_readiness(rows):
    roster = [tuple(row['identity']) for row in rows]
    if len(roster) != len(CASES) or set(roster) != set(CASES):
        raise ValueError('seal each disclosed family and law on its registered engineering history')
    waves = [row['arms'][study.PRIMARY] for row in rows if row['identity'][0] == WAVE]
    if not any(any(route == study.learner.simple.TAG for route, *_ in arm['approved']) for arm in waves):
        raise ValueError('readiness must exercise admission of a checked constant command')
    if not any(arm['repair'] for arm in waves):
        raise ValueError('readiness must exercise a return map after a changing objective')
    for row in rows:
        if row['identity'][0] in (NATIVE, SEARCH, FLOW):
            base, new = row['arms'][study.REFERENCE], row['arms'][study.PRIMARY]
            if new['gates'] or base['approved'] != new['approved'] or base['gains'] != new['gains']:
                raise ValueError('preserve the low-variation disclosed histories exactly')


def manifest():
    previous = prior.lock()
    evidence = read_json(ROOT / PREVIOUS)
    if (previous != PREVIOUS_LOCK or evidence['registration'] != previous or evidence['shards'] != 240 or
            evidence['matched_draws'] != 15360 or evidence['byte_exact'] != evidence['histories']):
        raise ValueError('authenticate the preceding held-out result before sealing this successor')
    return dict(baseline=previous, sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the learner or scoring changed after its authenticated seal')
    return file_hash(LOCK)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-replays', type=Path)
    mode.add_argument('--output', type=Path)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    seal = verify() if args.output else None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(replay, CASES))
    check_readiness(rows)
    destination = args.output or args.prepare_replays
    destination.parent.mkdir(parents=True, exist_ok=True)
    if args.prepare_replays:
        write_json(destination, rows)
    elif json.loads(json.dumps(rows)) == read_json(REPLAYS):
        write_json(destination, dict(learner=seal, replays=rows))
    else:
        raise ValueError('the hosted replay differs from the disclosed freeze')


if __name__ == '__main__':
    main()
