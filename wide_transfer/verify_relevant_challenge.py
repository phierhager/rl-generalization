"""Seal the repair and challenge-scope comparison before choosing tasks."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_conditional_repair import verify as verify_previous


SOURCES = (
    '.github/workflows/wide-transfer-relevant-challenge-freeze.yml',
    'WIDE_TRANSFER_RELEVANT_CHALLENGE_FREEZE.md',
    'wide_transfer/relevant_challenge.py',
    'wide_transfer/relevant_challenge_transfer.py',
    'wide_transfer/relevant_challenge_evaluation.py',
    'wide_transfer/relevant_challenge_study.py',
    'wide_transfer/tests/test_relevant_challenge.py',
    'wide_transfer/verify_relevant_challenge.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'relevant-challenge-learner-lock.json'


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the learner or prospective challenge evaluation changed after freezing')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
