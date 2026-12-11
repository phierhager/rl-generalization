"""Seal feedback composition and its assessment before external task selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_event_allocation import verify as verify_previous


SOURCES = (
    '.github/workflows/wide-transfer-feedback-composition-freeze.yml',
    '.github/workflows/wide-transfer-feedback-composition-panel.yml',
    'WIDE_TRANSFER_FEEDBACK_COMPOSITION_FREEZE.md',
    'wide_transfer/feedback_composition.py',
    'wide_transfer/feedback_composition_guard.py',
    'wide_transfer/feedback_composition_admission.py',
    'wide_transfer/feedback_composition_transfer.py',
    'wide_transfer/feedback_composition_evaluation.py',
    'wide_transfer/feedback_composition_study.py',
    'wide_transfer/recourse-substitute-native-requirements.txt',
    'wide_transfer/tests/test_feedback_composition.py',
    'wide_transfer/verify_feedback_composition.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'feedback-composition-learner-lock.json'


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the feedback composition learner or evaluation changed after the seal')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
