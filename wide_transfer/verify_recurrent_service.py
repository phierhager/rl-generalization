"""Verify the recurrent service learner and scorer before selecting new task mechanics."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_recurrent_options import verify as verify_previous


SOURCES = (
    '.github/workflows/wide-transfer-recurrent-service-freeze.yml',
    '.github/workflows/wide-transfer-recurrent-service-panel.yml',
    'WIDE_TRANSFER_RECURRENT_SERVICE_FREEZE.md',
    'wide_transfer/pressure_role_frontier.py',
    'wide_transfer/recurrent_service_online.py',
    'wide_transfer/recurrent_service_evaluation.py',
    'wide_transfer/recurrent_service_receipts.py',
    'wide_transfer/recurrent_service_smoke.py',
    'wide_transfer/recurrent_service_study.py',
    'wide_transfer/verify_recurrent_service.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'recurrent-service-learner-lock.json'


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the sealed recurrent service learner, scorer, or workflow changed')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
