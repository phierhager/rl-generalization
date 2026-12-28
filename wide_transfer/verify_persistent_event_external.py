"""Seal the learner and evaluation before choosing the next external tasks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import persistent_event_recovery_development as portfolio
from wide_transfer.verify import ROOT


LOCK = ROOT/'wide_transfer'/'persistent-event-external-learner-lock.json'
REPLAYS = ROOT/'wide_transfer'/'persistent-event-external-freeze-replays.json'
SOURCES = ('.github/workflows/wide-transfer-persistent-event-external-freeze.yml',
           '.github/workflows/wide-transfer-persistent-event-external-panel.yml',
           'WIDE_TRANSFER_PERSISTENT_EVENT_EXTERNAL_FREEZE.md', 'wide_transfer/verify_persistent_event_external.py',
           'wide_transfer/persistent_event_external_evaluation.py', 'wide_transfer/persistent_event_external_study.py',
           'wide_transfer/persistent-event-external-freeze-replays.json',
           'wide_transfer/persistent-event-recovery-development-verdict.json')
CHECKS = (('renewed_key_matching', 'stationary'), ('renewed_key_matching', 'objective'),
          ('latent_archive_restoration', 'objective'), ('ion_diffusion', 'dynamics'),
          ('renewed_keys_unprotected', 'unspecified'), ('renewed_keys_unprotected', 'misdeclared'))


def replay():
    results = []
    for family, law in CHECKS:
        record = portfolio.evaluate((family, law, portfolio.ENGINEERING))
        packed = (json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
        results.append(dict(family=family, law=law, draw=portfolio.ENGINEERING, sha256=sha256(packed).hexdigest()))
    return results


def manifest():
    return dict(development=portfolio.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the preselected learner or its external evaluation changed')
    return file_hash(LOCK)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    seal = verify()
    replayed = replay()
    if replayed != read_json(REPLAYS):
        raise ValueError('the six declared engineering comparisons did not reproduce')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, dict(learner=seal, engineering_replays=replayed))
