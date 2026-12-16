"""Freeze the scope alarm and comparisons before selecting new families."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_repair_validation import verify as verify_previous


SOURCES = (
    '.github/workflows/wide-transfer-scope-monitor-freeze.yml',
    'WIDE_TRANSFER_SCOPE_MONITOR_FREEZE.md',
    'wide_transfer/scope_shift_monitor.py',
    'wide_transfer/scope_monitor_transfer.py',
    'wide_transfer/scope_monitor_evaluation.py',
    'wide_transfer/scope_monitor_study.py',
    'wide_transfer/tests/test_scope_shift_monitor.py',
    'wide_transfer/verify_scope_monitor.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'scope-monitor-learner-lock.json'


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the scope monitor or prospective evaluation changed after freezing')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
