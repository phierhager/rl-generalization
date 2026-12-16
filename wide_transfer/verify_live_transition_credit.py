"""Reproduce the disclosed engineering outcomes before external task selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import live_readout_commitment_external_panel as disclosed
from wide_transfer.live_transition_credit_evaluation import Evaluation
from wide_transfer.verify import ROOT


LOCK = ROOT/'wide_transfer/live-transition-credit-learner-lock.json'
REPLAYS = ROOT/'wide_transfer/live-transition-credit-seal-replays.json'
SOURCES = (
    'WIDE_TRANSFER_LIVE_TRANSITION_CREDIT_FREEZE.md',
    '.github/workflows/wide-transfer-live-transition-credit-freeze.yml',
    '.github/workflows/wide-transfer-live-transition-credit-external.yml',
    'wide_transfer/live_transition_credit.py', 'wide_transfer/live_transition_credit_evaluation.py',
    'wide_transfer/live_transition_credit_study.py', 'wide_transfer/verify_live_transition_credit.py',
    'wide_transfer/tests/test_live_transition_credit.py',
    'wide_transfer/live-transition-credit-seal-replays.json', 'wide_transfer/transition-exploration-lock.json',
    'wide_transfer/live-readout-commitment-external-lock.json', 'wide_transfer/public-witness-timing-lock.json',
    'wide_transfer/interventional_motion_external_headroom.py', 'wide_transfer/ranking_feature_selection_study.py',
)
PANEL = Evaluation('disclosed-live-transition-credit-seal', disclosed.FAMILIES, disclosed.regimes, disclosed.Episodes,
                   disclosed.reference, disclosed.witness, disclosed.floor, disclosed.raw_return, disclosed.ceiling,
                   nominations=disclosed.NOMINATIONS)
CASES = tuple((family, law, 1985999) for family in sorted(disclosed.FAMILIES) for law in disclosed.regimes(family))


def replay(identity):
    row = PANEL.case(*identity)
    wire = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    return dict(identity=identity, sha256=sha256(wire).hexdigest(), arms=row['arms'])


def reproduce(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(replay, CASES))


def manifest():
    return {name: file_hash(ROOT/name) for name in SOURCES}


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('a sealed learner, threshold or external workflow changed')
    return file_hash(LOCK)


def report(output):
    signature = verify()
    rows = reproduce(2)
    if json.loads(json.dumps(rows)) != read_json(REPLAYS):
        raise ValueError('the disclosed engineering outcomes changed')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, dict(learner=signature, disclosed_replays=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)
