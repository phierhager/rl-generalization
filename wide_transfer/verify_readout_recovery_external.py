"""Verify the readout learner and evaluation before selecting unfamiliar tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import readout_recovery_external_evaluation as evaluation
from wide_transfer import readout_role_repair_study as development
from wide_transfer import timed_readout_external_panel as disclosed
from wide_transfer.verify import ROOT


LOCK = ROOT/'wide_transfer'/'readout-recovery-external-learner-lock.json'
REPLAYS = ROOT/'wide_transfer'/'readout-recovery-external-freeze-replays.json'
SOURCES = ('.github/workflows/wide-transfer-readout-recovery-external-freeze.yml',
           '.github/workflows/wide-transfer-readout-recovery-external-panel.yml',
           'WIDE_TRANSFER_READOUT_RECOVERY_EXTERNAL_FREEZE.md', 'wide_transfer/verify_readout_recovery_external.py',
           'wide_transfer/readout_recovery_external_evaluation.py', 'wide_transfer/readout_recovery_external_study.py',
           'wide_transfer/budget_clock_watch.py', 'wide_transfer/readout_monitor_clock_diagnostic.py',
           'wide_transfer/readout-monitor-clock-diagnostic.csv', 'wide_transfer/readout-role-repair-development-verdict.json',
           'wide_transfer/readout-recovery-external-freeze-replays.json')
CHECKS = ((disclosed.MEMORY_FAMILY, 'stationary'), (disclosed.MEMORY_FAMILY, 'dynamics'),
          (disclosed.MEMORY_FAMILY, 'objective'), (disclosed.MEMORY_FAMILY, 'observation'),
          (disclosed.MEMORY_FAMILY, 'actions'), (disclosed.MEMBRANE, 'dynamics'), (disclosed.MEMBRANE, 'actions'),
          (disclosed.NATIVE, 'stationary'), (disclosed.NATIVE, 'dynamics'), (disclosed.NATIVE, 'actions'),
          (disclosed.REFUSAL, 'unspecified'), (disclosed.REFUSAL, 'misdeclared'))


DISCLOSED = evaluation.Evaluation(development.NAMESPACE, development.FAMILIES, development.regimes, disclosed.Episodes,
                                  disclosed.reference, disclosed.witness, disclosed.floor, disclosed.raw_return,
                                  disclosed.ceiling, memory_family=development.MEMORY_FAMILY,
                                  nominations=development.NOMINATIONS)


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
        raise ValueError('the learner or evaluation changed after the preselection seal')
    return file_hash(LOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    target = parser.parse_args().output
    signature = verify()
    checks = replay()
    if read_json(REPLAYS) != checks:
        raise ValueError('the previously disclosed learner replay changed')
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, dict(learner=signature, engineering_replays=checks))
