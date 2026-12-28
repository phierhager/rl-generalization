"""Reproduce the learner on disclosed histories before its external suite is chosen."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import evidence_selected_external_panel as disclosed
from wide_transfer import public_cue_memory_study as memory
from wide_transfer import public_cue_transfer_evaluation as study
from wide_transfer import verify_evidence_selected as previous
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/public-cue-transfer-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/public-cue-transfer-disclosed-replays.json'
NEW_SOURCES = (
    'WIDE_TRANSFER_PUBLIC_CUE_TRANSFER_FREEZE.md', 'WIDE_TRANSFER_PUBLIC_CUE_MEMORY_RESULTS.md',
    '.github/workflows/wide-transfer-public-cue-transfer-freeze.yml',
    '.github/workflows/wide-transfer-public-cue-transfer-qualification.yml',
    'wide_transfer/public_cue_transfer.py', 'wide_transfer/public_cue_transfer_evaluation.py',
    'wide_transfer/verify_public_cue_transfer.py', 'wide_transfer/public-cue-transfer-disclosed-replays.json',
    'wide_transfer/evidence-selected-learner-lock.json', 'wide_transfer/evidence-selected-qualification-lock.json',
    'wide_transfer/public-cue-memory-lock.json', 'wide_transfer/public-cue-memory-verdict.json',
)
SOURCES = tuple(dict.fromkeys((*NEW_SOURCES, *previous.SOURCES, *memory.SOURCES)))
DRAW = 2053999
CASES = (
    *((family, law, DRAW) for family in sorted(disclosed.FAMILIES) for law in disclosed.regimes(family)),
    (previous.TERMINAL[0], 'observation', DRAW), (previous.TERMINAL[1], 'dynamics', DRAW),
    (previous.MOTION[0], 'dynamics', DRAW), (previous.MOTION[1], 'actions', DRAW),
    (previous.MOTION[2], 'objective', DRAW), (previous.REPORTS[1], 'dynamics', DRAW),
    (previous.REPORTS[0], 'objective', DRAW),
)


def replay(identity):
    family, law, _ = identity
    design = disclosed if family in disclosed.FAMILIES else previous.fixture(family, law)
    record = study.compare(design, identity)
    data = (json.dumps(record, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    arms = {}
    for arm, result in record['arms'].items():
        if result.get('refused'):
            arms[arm] = result
        else:
            attempts = result['trials']
            arms[arm] = dict(final=result['scores']['final']['gain'], early=result['scores']['early']['gain'],
                             cumulative=result['cumulative_gain'], alarms=result['alarms'],
                             renewed=len(result['sequence_renewals']),
                             attempts=[(trial['route'], trial['approval'], trial['archive_role'], trial['cue_pressure'])
                                       for trial in attempts])
    return dict(identity=identity, sha256=sha256(data).hexdigest(), arms=arms)


def reproduce(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(replay, CASES))


def manifest():
    memory.seal()
    predecessor = read_json(previous.LOCK)
    files = {name: file_hash(ROOT / name) for name in SOURCES}
    if any(files[name] != digest for name, digest in predecessor.items()):
        raise ValueError('the previously verified control and monitor must remain frozen')
    return files


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen learner or scorer changed')
    return file_hash(LOCK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--output', type=Path)
    actions.add_argument('--disclosed-replays', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    digest = verify() if args.output is not None else None
    observed = reproduce(args.workers)
    if args.disclosed_replays is not None:
        write_json(args.disclosed_replays, observed)
    else:
        if json.loads(json.dumps(observed)) != read_json(REPLAYS):
            raise ValueError('hosted engineering histories differed from the locked evidence')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, dict(learner=digest, replays=observed))


if __name__ == '__main__':
    main()
