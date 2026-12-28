"""Verify the phase-repair portfolio on disclosed fixtures before task selection."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import cyclic_archive_external_evaluation as external
from wide_transfer import cyclic_archive_study as development
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer' / 'cyclic-archive-external-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer' / 'cyclic-archive-external-freeze-replays.json'
SOURCES = ('.github/workflows/wide-transfer-cyclic-archive-external-freeze.yml',
           '.github/workflows/wide-transfer-cyclic-archive-external-panel.yml',
           'WIDE_TRANSFER_CYCLIC_ARCHIVE_EXTERNAL_FREEZE.md', 'wide_transfer/verify_cyclic_archive_external.py',
           'wide_transfer/cyclic_archive_external_evaluation.py', 'wide_transfer/cyclic_archive_external_study.py',
           'wide_transfer/cyclic-archive-external-freeze-replays.json', 'wide_transfer/cyclic-archive-development-verdict.json')
ABSORBER, DOSING = development.CYCLIC
SUPPLIER, REFUSAL = development.MEMORY_FAMILY, development.REFUSAL
CHECKS = ((ABSORBER, 'stationary'), (ABSORBER, 'dynamics'), (ABSORBER, 'observation'),
          (DOSING, 'dynamics'), (DOSING, 'objective'), (SUPPLIER, 'objective'),
          (REFUSAL, 'unspecified'), (REFUSAL, 'misdeclared'))


def replay():
    panel = external.Evaluation(development.NAMESPACE, development.FAMILIES, development.regimes, development.construct,
                                development.reference, development.witness, development.floor, raw_return,
                                development.ceiling, memory_family=SUPPLIER, nominations=development.NOMINATIONS)
    proofs = []
    for family, law in CHECKS:
        draw = development.ENGINEERING
        row = panel.case(family, law, draw)
        external.validate(panel, row, (family, law, draw))
        payload = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
        proofs.append(dict(family=family, law=law, draw=draw, sha256=sha256(payload).hexdigest()))
    return proofs


def manifest():
    return dict(development=development.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the phase-repair learner or assessment changed after the preselection seal')
    return file_hash(LOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    path = parser.parse_args().output
    seal = verify()
    checked = replay()
    if checked != read_json(REPLAYS):
        raise ValueError('the preselection replays differ from the declared disclosed fixtures')
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, dict(learner=seal, engineering_replays=checked))
