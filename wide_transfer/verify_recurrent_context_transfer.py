"""Verify the exact learner and assessment sealed before selection of external tasks."""

from confirmatory.study import file_hash, read_json
from wide_transfer.recurrent_context_support import seal as context_lock
from wide_transfer.verify import ROOT
from wide_transfer.verify_recurrent_replication import verify as recurrence_lock


LOCK = ROOT / 'wide_transfer' / 'recurrent-context-transfer-learner-lock.json'
SOURCES = ('.github/workflows/wide-transfer-recurrent-context-transfer-freeze.yml',
           '.github/workflows/wide-transfer-recurrent-context-transfer-panel.yml',
           'WIDE_TRANSFER_RECURRENT_CONTEXT_TRANSFER_FREEZE.md',
           'wide_transfer/recurrent-replication-native-requirements.txt',
           'wide_transfer/recurrent_prefix_choice_development.py',
           'wide_transfer/recurrent_context_transfer_evaluation.py',
           'wide_transfer/recurrent_context_transfer_smoke.py',
           'wide_transfer/recurrent_context_transfer_study.py',
           'wide_transfer/verify_recurrent_context_transfer.py',
           'wide_transfer/recurrent-context-support-verdict.json')


def manifest():
    return dict(recurrence=recurrence_lock(), balanced_context=context_lock(),
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the learner, source workflow or assessment changed after the preselection freeze')
    return file_hash(LOCK)


if __name__ == '__main__':
    print(verify())
