"""Verify that the unchanged learner and replication scorer precede task inspection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.recurrent_screen_panel import lock as verify_disclosed_panel
from wide_transfer.verify import ROOT


SOURCES = (
    '.github/workflows/wide-transfer-recurrent-replication-freeze.yml',
    '.github/workflows/wide-transfer-recurrent-replication-panel.yml',
    'WIDE_TRANSFER_RECURRENT_REPLICATION_FREEZE.md',
    'wide_transfer/recurrent_replication_evaluation.py',
    'wide_transfer/recurrent_replication_smoke.py',
    'wide_transfer/recurrent_replication_study.py',
    'wide_transfer/verify_recurrent_replication.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'recurrent-replication-learner-lock.json'


def manifest():
    return dict(preceding=verify_disclosed_panel(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the sealed recurrence learner, replication workflow or adaptation measurement changed')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
