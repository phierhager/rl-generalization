"""Seal shared event logging before inspecting external task mechanisms."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_event_timed import verify as verify_previous


SOURCES = (
    '.github/workflows/wide-transfer-shared-event-freeze.yml',
    'WIDE_TRANSFER_SHARED_EVENT_FREEZE.md',
    'wide_transfer/event_marker_bank.py',
    'wide_transfer/shared_event_log.py',
    'wide_transfer/shared_event_admission.py',
    'wide_transfer/shared_event_transfer.py',
    'wide_transfer/shared_event_evaluation.py',
    'wide_transfer/shared_event_study.py',
    'wide_transfer/tests/test_shared_event_log.py',
    'wide_transfer/verify_shared_event.py',
)
MANIFEST = ROOT / 'wide_transfer' / 'shared-event-learner-lock.json'


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError('the sealed shared event learner or evaluation changed')
    return file_hash(MANIFEST)


if __name__ == '__main__':
    print(verify())
