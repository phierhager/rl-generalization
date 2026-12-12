"""Verify the recurrent option learner and scorer before selecting task families."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_lease_retention import verify as verify_previous


SOURCES = (
    '.github/workflows/wide-transfer-recurrent-option-freeze.yml',
    '.github/workflows/wide-transfer-recurrent-option-panel.yml',
    'WIDE_TRANSFER_RECURRENT_OPTION_FREEZE.md',
    'wide_transfer/recurrent_option_learning.py',
    'wide_transfer/recurrent_option_online.py',
    'wide_transfer/recurrent_option_evaluation.py',
    'wide_transfer/recurrent_option_receipts.py',
    'wide_transfer/recurrent_option_smoke.py',
    'wide_transfer/recurrent_option_study.py',
    'wide_transfer/verify_recurrent_options.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'recurrent-option-learner-lock.json'


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the sealed recurrent learner, assessor, or workflow changed')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
