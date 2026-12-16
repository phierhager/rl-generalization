"""Seal the candidate and its evaluation before external task selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_local_repeat import verify as verify_previous


SOURCES = (
    '.github/workflows/wide-transfer-recourse-substitute-freeze.yml',
    'WIDE_TRANSFER_RECOURSE_SUBSTITUTE_FREEZE.md',
    'wide_transfer/recourse_substitute.py',
    'wide_transfer/recourse_substitute_guard.py',
    'wide_transfer/recourse_substitute_transfer.py',
    'wide_transfer/recourse_substitute_evaluation.py',
    'wide_transfer/recourse_substitute_study.py',
    'wide_transfer/tests/test_recourse_substitute.py',
    'wide_transfer/verify_recourse_substitute.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'recourse-substitute-learner-lock.json'


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the frozen substitute or evaluation rules changed')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
