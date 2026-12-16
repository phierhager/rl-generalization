"""Seal the complete checked cue-role comparison before selecting the external tasks."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_feedback_composition import verify as verify_previous


SOURCES = (
    '.github/workflows/wide-transfer-feedback-role-freeze.yml',
    '.github/workflows/wide-transfer-feedback-role-panel.yml',
    'WIDE_TRANSFER_FEEDBACK_ROLE_FREEZE.md',
    'wide_transfer/feedback_role_scope.py',
    'wide_transfer/feedback_role_guard.py',
    'wide_transfer/feedback_role_admission.py',
    'wide_transfer/feedback_role_transfer.py',
    'wide_transfer/feedback_role_evaluation.py',
    'wide_transfer/feedback_role_study.py',
    'wide_transfer/recourse-substitute-native-requirements.txt',
    'wide_transfer/tests/test_feedback_role_guard.py',
    'wide_transfer/verify_feedback_role.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'feedback-role-learner-lock.json'


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the cue-role learner or evaluation changed after the seal')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
