"""Seal the recourse comparison before selecting task families."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_relevant_challenge import verify as verify_previous


SOURCES = (
    '.github/workflows/wide-transfer-local-repeat-freeze.yml',
    'WIDE_TRANSFER_LOCAL_REPEAT_FREEZE.md',
    'wide_transfer/local_repeat_repair.py',
    'wide_transfer/local_repeat_guard.py',
    'wide_transfer/local_repeat_transfer.py',
    'wide_transfer/local_repeat_evaluation.py',
    'wide_transfer/local_repeat_study.py',
    'wide_transfer/tests/test_local_repeat_repair.py',
    'wide_transfer/verify_local_repeat.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'local-repeat-learner-lock.json'


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the recourse controller or prospective evaluation changed after freezing')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
