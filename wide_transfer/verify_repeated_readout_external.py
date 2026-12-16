"""Seal repeated-measurement qualification before selecting new tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import repeated_readout_external_evaluation as evaluation
from wide_transfer import repeated_readout_study as development
from wide_transfer.verify import ROOT


LOCK = ROOT/'wide_transfer'/'repeated-readout-external-learner-lock.json'
REPLAYS = ROOT/'wide_transfer'/'repeated-readout-external-freeze-replays.json'
SOURCES = ('.github/workflows/wide-transfer-repeated-readout-external-freeze.yml',
           '.github/workflows/wide-transfer-repeated-readout-external-panel.yml',
           'WIDE_TRANSFER_REPEATED_READOUT_EXTERNAL_FREEZE.md', 'wide_transfer/verify_repeated_readout_external.py',
           'wide_transfer/repeated_readout_external_evaluation.py', 'wide_transfer/repeated_readout_external_study.py',
           'wide_transfer/repeated-readout-external-freeze-replays.json',
           'wide_transfer/repeated-readout-development-verdict.json')
CHECKS = tuple((development.MEMORY_FAMILY, law) for law in development.regimes(development.MEMORY_FAMILY)) + (
    (development.disclosed.NATIVE, 'actions'), (development.disclosed.CONTINUOUS, 'dynamics'),
    (development.disclosed.CONTINUOUS, 'observation'),
    (development.disclosed.REFUSAL, 'unspecified'), (development.disclosed.REFUSAL, 'misdeclared'))


DISCLOSED = evaluation.Evaluation(development.NAMESPACE, development.FAMILIES, development.regimes,
                                  development.disclosed.Episodes, development.disclosed.reference,
                                  development.disclosed.witness, development.disclosed.floor,
                                  development.disclosed.raw_return, development.disclosed.ceiling,
                                  memory_family=development.MEMORY_FAMILY, nominations=development.NOMINATIONS)


def check(fixture):
    family, law = fixture
    draw = development.ENGINEERING
    row = DISCLOSED.case(family, law, draw)
    evaluation.validate(DISCLOSED, row, (family, law, draw))
    payload = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    return dict(family=family, law=law, draw=draw, sha256=sha256(payload).hexdigest())


def replay():
    with ProcessPoolExecutor(max_workers=2) as pool:
        return list(pool.map(check, CHECKS))


def manifest():
    return dict(development=development.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the repeated-readout learner or external evaluation changed after sealing')
    return file_hash(LOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    target = parser.parse_args().output
    signature = verify()
    checks = replay()
    if read_json(REPLAYS) != checks:
        raise ValueError('the disclosed repeated-readout replay changed')
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, dict(learner=signature, engineering_replays=checks))
