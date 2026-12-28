"""Seal public event timing and its evaluation before inspecting new families."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_repair_admission import verify as verify_previous


SOURCES = (
    '.github/workflows/wide-transfer-event-timed-freeze.yml',
    'WIDE_TRANSFER_EVENT_TIMED_FREEZE.md',
    'wide_transfer/event_timed_repair.py',
    'wide_transfer/event_timed_guard.py',
    'wide_transfer/event_timed_admission.py',
    'wide_transfer/event_timed_transfer.py',
    'wide_transfer/event_timed_evaluation.py',
    'wide_transfer/event_timed_study.py',
    'wide_transfer/tests/test_event_timed_repair.py',
    'wide_transfer/verify_event_timed.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'event-timed-learner-lock.json'


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the event timing learner or its evaluation changed after the seal')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
