"""Authenticate the composed learner before selecting any new task family."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import return_probe_budget_study as previous
from wide_transfer import return_probe_structure_portfolio as portfolio
from wide_transfer.verify import ROOT


BASE = 'return-probe-structure-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
REPLAYS = ROOT / f'wide_transfer/{BASE}-disclosed-replays.json'
PREVIOUS = ROOT / 'wide_transfer/return-probe-budget-development-verification.json'
NAMESPACE, DRAW = 'disclosed-evidence-structure-readiness', 2240600
STACK, GROUP, REFUSAL = previous.STACK, previous.heldout.tasks.GROUP, previous.REFUSAL
BEACON = portfolio.live.BEACON
FAMILIES = (*previous.NOMINATIONS, BEACON)
CASES = tuple((family, law, DRAW) for family in FAMILIES for law in previous.regimes(STACK))
CASES += tuple((family, law, DRAW+1) for family, law in ((GROUP, 'objective'), (STACK, 'actions')))
CASES += tuple((REFUSAL, law, DRAW) for law in previous.regimes(REFUSAL))
SOURCES = (
    'WIDE_TRANSFER_RETURN_PROBE_STRUCTURE_FREEZE.md',
    '.github/workflows/wide-transfer-return-probe-structure-freeze.yml',
    'wide_transfer/return_probe_structure_portfolio.py',
    'wide_transfer/return_probe_structure_transfer_runner.py',
    'wide_transfer/verify_return_probe_structure_transfer.py',
    'wide_transfer/exclusive_readout_development.py',
    'wide_transfer/exclusive_readout_live_development.py',
    'wide_transfer/exclusive-readout-development.csv',
    'wide_transfer/exclusive-readout-live-development.csv',
    'wide_transfer/return-probe-budget-development-lock.json',
    'WIDE_TRANSFER_EXCLUSIVE_READOUT_LIVE_DEVELOPMENT.md',
    str(PREVIOUS.relative_to(ROOT)), str(REPLAYS.relative_to(ROOT)),
)


def replay(identity):
    family = identity[0]
    panel = previous.panel(family) if family in previous.FAMILIES else portfolio.live.simple.disclosed.panel(family)
    result = portfolio.compare(panel, identity, namespace=NAMESPACE)
    arms = {}
    for arm, trace in result['arms'].items():
        if family == REFUSAL:
            if trace != dict(refused=True, spent=0):
                raise ValueError('refuse unavailable protection before gathering experience')
            arms[arm] = trace
            continue
        if trace['paid_loss'] or trace['scope_failure']:
            raise ValueError(f'{identity} and {arm} failed protected scope')
        approved = tuple((trial['route'], trial['start'], trial['finish']) for trial in trace['trials'] if trial['approval'])
        arms[arm] = dict(approved=approved, raw_loss=trace['any_raw_loss'],
                         alarms=trace['alarms'], gain={phase: score['gain'] for phase, score in trace['scores'].items()},
                         cumulative_gain=trace['cumulative_gain'], **trace['return_map_evidence'])
    payload = json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return dict(identity=identity, sha256=sha256(payload).hexdigest(), arms=arms)


def check_readiness(records):
    names = [tuple(row['identity']) for row in records]
    if len(names) != len(CASES) or set(names) != set(CASES):
        raise ValueError('replay every disclosed readiness case exactly once')
    circuit = [row['arms'][portfolio.PRIMARY] for row in records if row['identity'][0] == STACK]
    if not any(any(route == portfolio.budget.TAG for route, *_ in trace['approved']) for trace in circuit):
        raise ValueError('exercise a protected schedule admission in readiness')
    matching = [row['arms'][portfolio.PRIMARY] for row in records if tuple(row['identity'][:2]) == (GROUP, 'objective')]
    if not any(trace['archive_nominations'] and trace['gain']['final'] > .80 for trace in matching):
        raise ValueError('exercise an objective recertification using the rechecked reply structure')


def manifest():
    lock = previous.lock()
    proof = read_json(PREVIOUS)
    if (proof['registration'] != lock or proof['shards'] != 148 or proof['matched_draws'] != 9472
            or proof['byte_exact'] != proof['histories']):
        raise ValueError('complete verification of the registered probe allocation study before sealing')
    return dict(preceding=lock, sources={file: file_hash(ROOT / file) for file in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen learner or scoring changed after preselection')
    return file_hash(LOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--prepare-replays', type=Path)
    modes.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    lock = verify() if args.output else None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(replay, CASES))
    check_readiness(records)
    destination = args.output or args.prepare_replays
    destination.parent.mkdir(parents=True, exist_ok=True)
    if args.prepare_replays:
        write_json(destination, records)
    elif json.loads(json.dumps(records)) == read_json(REPLAYS):
        write_json(destination, dict(learner=lock, replays=records))
    else:
        raise ValueError('the hosted readiness replay differs from the freeze')
