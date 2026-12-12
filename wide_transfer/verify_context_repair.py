"""Verify the allocation, controller, auditor, and scorer seal before selecting tasks."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_history_repair import verify as verify_previous


SOURCES = (
    '.github/workflows/wide-transfer-context-repair-freeze.yml',
    '.github/workflows/wide-transfer-context-repair-panel.yml',
    'WIDE_TRANSFER_CONTEXT_REPAIR_FREEZE.md',
    'wide_transfer/context_balanced_probes.py',
    'wide_transfer/context_repair.py',
    'wide_transfer/context_repair_evaluation.py',
    'wide_transfer/context_repair_receipts.py',
    'wide_transfer/context_repair_study.py',
    'wide_transfer/repeated_response.py',
    'wide_transfer/tests/test_context_repair.py',
    'wide_transfer/verify_context_repair.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'context-repair-learner-lock.json'


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the context learner or evaluator changed after its hosted seal')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
