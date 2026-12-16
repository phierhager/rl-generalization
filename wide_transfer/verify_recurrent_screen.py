"""Verify the recurrent screen sources before inspecting prospective task families."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_recurrent_service import verify as verify_previous


SOURCES = (
    '.github/workflows/wide-transfer-recurrent-screen-freeze.yml',
    '.github/workflows/wide-transfer-recurrent-screen-panel.yml',
    'WIDE_TRANSFER_RECURRENT_SCREEN_FREEZE.md',
    'wide_transfer/recurrent-option-native-requirements.txt',
    'wide_transfer/recurrent_failure_budget_development.py',
    'wide_transfer/recurrent_failure_budget_receipts.py',
    'wide_transfer/recurrent_failure_budget_smoke.py',
    'wide_transfer/recurrent_global_screen.py',
    'wide_transfer/recurrent_pressure_admission_development.py',
    'wide_transfer/recurrent_screen_evaluation.py',
    'wide_transfer/recurrent_screen_smoke.py',
    'wide_transfer/recurrent_screen_study.py',
    'wide_transfer/reset_receipt_development.py',
    'wide_transfer/trajectory_screen_development.py',
    'wide_transfer/verify_recurrent_screen.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'recurrent-screen-learner-lock.json'


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the sealed screen learner, lifecycle, scorer or workflow changed')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
