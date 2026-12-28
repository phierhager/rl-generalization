"""Seal trial allocation and its comparisons before external task selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_shared_event import verify as verify_previous


SOURCES = (
    '.github/workflows/wide-transfer-event-allocation-freeze.yml',
    '.github/workflows/wide-transfer-event-allocation-panel.yml',
    'WIDE_TRANSFER_EVENT_ALLOCATION_FREEZE.md',
    'wide_transfer/event_trial_allocation.py',
    'wide_transfer/event_allocation_admission.py',
    'wide_transfer/event_allocation_transfer.py',
    'wide_transfer/event_allocation_evaluation.py',
    'wide_transfer/event_allocation_study.py',
    'wide_transfer/tests/test_event_trial_allocation.py',
    'wide_transfer/verify_event_allocation.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'event-allocation-learner-lock.json'


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the event allocation learner or evaluation changed after its seal')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
