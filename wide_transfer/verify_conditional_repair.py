"""Seal the conditional policy comparison before task selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_scope_monitor import verify as verify_previous


SOURCES = (
    '.github/workflows/wide-transfer-conditional-repair-freeze.yml',
    'WIDE_TRANSFER_CONDITIONAL_REPAIR_FREEZE.md',
    'wide_transfer/conditional_repair.py',
    'wide_transfer/conditional_repair_transfer.py',
    'wide_transfer/conditional_repair_evaluation.py',
    'wide_transfer/conditional_repair_study.py',
    'wide_transfer/tests/test_conditional_repair.py',
    'wide_transfer/verify_conditional_repair.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'conditional-repair-learner-lock.json'


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the conditional repair or prospective evaluation changed after freezing')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
