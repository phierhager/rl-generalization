"""Seal the audit allocation, recovery fitter, and evaluation before task selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.allocated_repair import MONITORS
from wide_transfer.verify import ROOT
from wide_transfer.verify_protected_prefix import verify as verify_previous


DRAWS = tuple(range(1160800, 1162848))
ENGINEERING = 1163199
MONITOR = 'common_rate'
SOURCES = (
    '.github/workflows/wide-transfer-allocated-repair-freeze.yml',
    '.github/workflows/wide-transfer-allocated-repair-panel.yml',
    'WIDE_TRANSFER_ALLOCATED_REPAIR_FREEZE.md',
    'wide_transfer/allocated_feedback_study.py',
    'wide_transfer/allocated_repair.py',
    'wide_transfer/allocated_repair_evaluation.py',
    'wide_transfer/allocated_repair_qualification.py',
    'wide_transfer/allocated_repair_study.py',
    'wide_transfer/budgeted_feedback_discovery.py',
    'wide_transfer/feedback_cue_ranking.py',
    'wide_transfer/feedback_screen_reranking.py',
    'wide_transfer/gain_allocation.py',
    'wide_transfer/recourse-substitute-native-requirements.txt',
    'wide_transfer/tests/test_allocated_repair_verdict.py',
    'wide_transfer/tests/test_gain_allocation.py',
    'wide_transfer/verify_allocated_repair.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'allocated-repair-learner-lock.json'


def manifest():
    if MONITOR not in MONITORS:
        raise ValueError('the withdrawal monitor must be fixed before the learner seal')
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the learner or assessment changed after its source seal')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
