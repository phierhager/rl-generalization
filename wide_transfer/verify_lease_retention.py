"""Verify the metered-lease learner and scorer before selecting new families."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_repeat_assurance import verify as verify_previous


SOURCES = (
    '.github/workflows/wide-transfer-lease-retention-freeze.yml',
    '.github/workflows/wide-transfer-lease-retention-panel.yml',
    'WIDE_TRANSFER_LEASE_RETENTION_FREEZE.md',
    'wide_transfer/absolute_lease_audit.py',
    'wide_transfer/challenge_lease_bound.py',
    'wide_transfer/lease_retention_evaluation.py',
    'wide_transfer/lease_retention_gate.py',
    'wide_transfer/lease_retention_smoke.py',
    'wide_transfer/lease_retention_study.py',
    'wide_transfer/lease_retention_transfer.py',
    'wide_transfer/tests/test_absolute_lease_audit.py',
    'wide_transfer/tests/test_challenge_lease_bound.py',
    'wide_transfer/verify_lease_retention.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'lease-retention-learner-lock.json'


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the metered learner, scorer, or frozen protocol changed after the seal')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
