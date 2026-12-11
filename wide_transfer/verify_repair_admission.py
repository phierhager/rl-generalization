"""Seal the metered repair and matched evaluation before selecting tasks."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_recourse_substitute import verify as verify_previous


SOURCES = (
    '.github/workflows/wide-transfer-repair-admission-freeze.yml',
    'WIDE_TRANSFER_REPAIR_ADMISSION_FREEZE.md',
    'wide_transfer/repair_admission.py',
    'wide_transfer/repair_admission_transfer.py',
    'wide_transfer/repair_admission_evaluation.py',
    'wide_transfer/repair_admission_study.py',
    'wide_transfer/tests/test_repair_admission.py',
    'wide_transfer/verify_repair_admission.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'repair-admission-learner-lock.json'


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the sealed repair admission learner or evaluation changed')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
