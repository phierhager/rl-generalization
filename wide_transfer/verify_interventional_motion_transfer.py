"""Reproduce disclosed cases before selecting an external motion panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import interventional_motion_development as previous
from wide_transfer import interventional_motion_transfer as study
from wide_transfer import renewal_readout_panel as disclosed
from wide_transfer.verify import ROOT


LOCK = ROOT/'wide_transfer/interventional-motion-transfer-learner-lock.json'
REPLAYS = ROOT/'wide_transfer/interventional-motion-transfer-freeze-replays.json'
SOURCES = ('WIDE_TRANSFER_INTERVENTIONAL_MOTION_FREEZE.md',
           '.github/workflows/wide-transfer-interventional-motion-freeze.yml',
           'wide_transfer/interventional_motion.py', 'wide_transfer/interventional_motion_rebinding.py',
           'wide_transfer/interventional_motion_monitor.py', 'wide_transfer/interventional_motion_transfer.py',
           'wide_transfer/interventional_motion_source_recovery.py', 'wide_transfer/verify_interventional_motion_transfer.py',
           'wide_transfer/interventional-motion-transfer-freeze-replays.json',
           'wide_transfer/interventional-motion-development-panel-verdict.json')
CHECKS = (*((disclosed.NATIVE, law, previous.ENGINEERING) for law in disclosed.regimes(disclosed.NATIVE)),
          (disclosed.NATIVE, 'actions', 1932954), (disclosed.NATIVE, 'actions', 1932956),
          (disclosed.CONTINUOUS, 'stationary', previous.ENGINEERING),
          (disclosed.MEMORY_FAMILY, 'objective', previous.ENGINEERING),
          *((disclosed.REFUSAL, law, previous.ENGINEERING) for law in disclosed.regimes(disclosed.REFUSAL)))
PANEL = study.Evaluation(previous.NAMESPACE, disclosed.FAMILIES, disclosed.regimes, disclosed.Episodes,
                         disclosed.reference, disclosed.witness, disclosed.floor, disclosed.raw_return,
                         disclosed.ceiling, nominations=disclosed.NOMINATIONS)


def check(identity):
    row = PANEL.case(*identity)
    study.validate(PANEL, row, identity)
    raw = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    primary = row['arms'][study.PRIMARY]
    return dict(family=identity[0], law=identity[1], draw=identity[2], sha256=sha256(raw).hexdigest(),
                refused=primary['refused'],
                offers=[score['offered_value'] for score in primary.get('scores', {}).values()])


def reproduce(workers=3):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(check, CHECKS))


def manifest():
    return dict(development_lock=previous.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the frozen motion learner or its disclosed engineering commitments changed')
    return file_hash(LOCK)


def report(output):
    signature = verify()
    results = reproduce(workers=2)
    if results != read_json(REPLAYS):
        raise ValueError('a disclosed motion engineering case differs from its frozen commitment')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, dict(learner=signature, disclosed_replays=results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)
