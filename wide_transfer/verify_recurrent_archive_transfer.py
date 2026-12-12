"""Seal archive repair and the external tests before any family selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.recurrent_archive_transforms_development import seal as development_seal
from wide_transfer.verify import ROOT


LOCK = ROOT/'wide_transfer'/'recurrent-archive-transfer-learner-lock.json'
SOURCES = ('.github/workflows/wide-transfer-recurrent-archive-transfer-freeze.yml',
           '.github/workflows/wide-transfer-recurrent-archive-transfer-panel.yml',
           'WIDE_TRANSFER_RECURRENT_ARCHIVE_TRANSFER_FREEZE.md',
           'wide_transfer/recurrent-replication-native-requirements.txt',
           'wide_transfer/recurrent_archive_transfer_evaluation.py',
           'wide_transfer/recurrent_archive_transfer_study.py',
           'wide_transfer/recurrent_archive_transfer_smoke.py',
           'wide_transfer/verify_recurrent_archive_transfer.py',
           'wide_transfer/recurrent-archive-transforms-verdict.json')


def manifest():
    return dict(development=development_seal(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the archive learner or external qualification changed after preselection')
    return file_hash(LOCK)


if __name__ == '__main__':
    print(verify())
