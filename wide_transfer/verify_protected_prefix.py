"""Seal the earlier independent audit and change monitor before task selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_feedback_role import verify as verify_previous


SOURCES = (
    '.github/workflows/wide-transfer-protected-prefix-freeze.yml',
    '.github/workflows/wide-transfer-protected-prefix-panel.yml',
    'WIDE_TRANSFER_PROTECTED_PREFIX_FREEZE.md',
    'wide_transfer/fixed_disagreement_audit.py',
    'wide_transfer/protected_prefix_collection.py',
    'wide_transfer/protected_prefix_drift.py',
    'wide_transfer/protected_prefix_evaluation.py',
    'wide_transfer/protected_prefix_evidence.py',
    'wide_transfer/protected_prefix_repair.py',
    'wide_transfer/protected_prefix_study.py',
    'wide_transfer/protected_prefix_transfer.py',
    'wide_transfer/recourse-substitute-native-requirements.txt',
    'wide_transfer/tests/test_protected_prefix_evidence.py',
    'wide_transfer/tests/test_withdrawal_change_evidence.py',
    'wide_transfer/withdrawal_change_evidence.py',
    'wide_transfer/verify_protected_prefix.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'protected-prefix-learner-lock.json'


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the early certificate or scope monitoring changed after the source seal')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
