"""Verify the reached-observation learner and evaluation before selecting held-out tasks."""

from confirmatory.study import file_hash, read_json
from wide_transfer.recurrent_zero_streak_study import seal as previous
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer' / 'recurrent-feedback-transfer-learner-lock.json'
SOURCES = ('.github/workflows/wide-transfer-recurrent-feedback-transfer-freeze.yml',
           '.github/workflows/wide-transfer-recurrent-feedback-transfer-panel.yml',
           'WIDE_TRANSFER_RECURRENT_FEEDBACK_TRANSFER_FREEZE.md',
           'wide_transfer/recurrent-replication-native-requirements.txt',
           'wide_transfer/recurrent_feedback_transfer_evaluation.py',
           'wide_transfer/recurrent_feedback_transfer_study.py',
           'wide_transfer/recurrent_feedback_transfer_smoke.py',
           'wide_transfer/verify_recurrent_feedback_transfer.py',
           'wide_transfer/recurrent-zero-streak-verdict.json')


def manifest():
    return dict(preceding=previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the feedback learner or its generalization assessment changed after preselection')
    return file_hash(LOCK)


if __name__ == '__main__':
    print(verify())
