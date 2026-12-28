"""Verify the response-assay learner and scorer before any task selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_context_repair import verify as verify_previous


SOURCES = (
    '.github/workflows/wide-transfer-repeat-assurance-freeze.yml',
    '.github/workflows/wide-transfer-repeat-assurance-panel.yml',
    'WIDE_TRANSFER_REPETITION_ASSURANCE_FREEZE.md',
    'wide_transfer/late_veto_stopping_development.py',
    'wide_transfer/repeat_assurance_evaluation.py',
    'wide_transfer/repeat_assurance_receipts.py',
    'wide_transfer/repeat_assurance_repair.py',
    'wide_transfer/repeat_assurance_study.py',
    'wide_transfer/repeated_veto.py',
    'wide_transfer/repetition_assay.py',
    'wide_transfer/tests/test_repetition_assay.py',
    'wide_transfer/verify_repeat_assurance.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'repeat-assurance-learner-lock.json'


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the response assay or scorer changed after its hosted seal')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
