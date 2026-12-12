"""Seal the combined learner before inspecting any additional task family."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import acquired_event_study as disclosed
from wide_transfer import combined_external_evaluation as external
from wide_transfer import observable_cycle_study as previous
from wide_transfer.triggered_audit_panel import raw_return
from wide_transfer.verify import ROOT


LOCK = ROOT/'wide_transfer'/'combined-external-learner-lock.json'
REPLAYS = ROOT/'wide_transfer'/'combined-external-freeze-replays.json'
SOURCES = ('.github/workflows/wide-transfer-combined-external-freeze.yml',
           '.github/workflows/wide-transfer-combined-external-panel.yml',
           'WIDE_TRANSFER_COMBINED_EXTERNAL_FREEZE.md', 'wide_transfer/verify_combined_external.py',
           'wide_transfer/combined_external_evaluation.py', 'wide_transfer/combined_external_study.py',
           'wide_transfer/combined_evidence_feedback.py', 'wide_transfer/retry_acquisition_feedback.py',
           'wide_transfer/combined-external-freeze-replays.json', 'wide_transfer/observable-cycle-development-verdict.json')
ABSORBER = disclosed.external.CONTINUOUS_FAMILY
MEMORY = disclosed.MEMORY_FAMILY
KEYS = disclosed.prior.MEMORY_FAMILY
REFUSAL = disclosed.external.REFUSAL
CHECKS = ((MEMORY, 'stationary'), (MEMORY, 'objective'), (ABSORBER, 'stationary'), (ABSORBER, 'dynamics'),
          (KEYS, 'actions'), (REFUSAL, 'unspecified'), (REFUSAL, 'misdeclared'))
DRAW = 1912999


def replay():
    panel = external.Evaluation('combined-portable-learner-seal', disclosed.FAMILIES, disclosed.regimes, disclosed.construct,
                                disclosed.reference, disclosed.witness, disclosed.floor, raw_return, disclosed.ceiling,
                                memory_family=MEMORY, nominations={MEMORY: 'objective', ABSORBER: 'dynamics', KEYS: 'actions'})
    proofs = []
    for family, law in CHECKS:
        row = panel.case(family, law, DRAW)
        external.validate(panel, row, (family, law, DRAW))
        payload = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
        proofs.append(dict(family=family, law=law, draw=DRAW, sha256=sha256(payload).hexdigest()))
    return proofs


def manifest():
    return dict(previous=previous.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the preselection combined learner or its assessment changed')
    return file_hash(LOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    path = parser.parse_args().output
    seal = verify()
    checked = replay()
    if checked != read_json(REPLAYS):
        raise ValueError('the hosted preselection comparison must reproduce the declared engineering rows')
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, dict(learner=seal, engineering_replays=checked))
