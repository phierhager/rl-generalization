"""Verify the protected learner before registering any new task mechanics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import adaptive_history_external_panel as disclosed
from wide_transfer import composed_feedback_external_panel as controls
from wide_transfer import edited_event_memory_study as edited
from wide_transfer import relational_preview_study as pair
from wide_transfer import structured_history_external_study as study
from wide_transfer import verify_adaptive_history_planning as previous
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/structured-history-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/structured-history-seal-replays.json'
SOURCES = (
    'WIDE_TRANSFER_STRUCTURED_HISTORY_FREEZE.md',
    '.github/workflows/wide-transfer-structured-history-freeze.yml',
    '.github/workflows/wide-transfer-structured-history-external.yml',
    'wide_transfer/structured_history_external_study.py',
    'wide_transfer/structured_history_portfolio.py',
    'wide_transfer/verify_structured_history.py',
    'wide_transfer/structured-history-seal-replays.json',
    'wide_transfer/adaptive-history-learner-lock.json',
    'wide_transfer/adaptive-history-external-lock.json',
    'wide_transfer/edited-event-memory-lock.json',
    'wide_transfer/edited-event-memory-verdict.json',
    'wide_transfer/relational-preview-lock.json',
    'wide_transfer/relational-preview-verdict.json',
)

CASES = tuple((family, law, 2013799) for family in sorted(disclosed.FAMILIES)
              for law in disclosed.regimes(family)) + (
                  (controls.tasks.STACK, 'dynamics', 2013799),
                  (controls.tasks.RAIL, 'objective', 2013799),
                  (controls.tasks.BOOKING, 'stationary', 2013799),
              )


def replay(identity):
    panel = disclosed.PANEL if identity[0] in disclosed.FAMILIES else controls.PANEL
    row = study.compare(panel, identity)
    wire = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    return dict(identity=identity, sha256=sha256(wire).hexdigest(), arms=row['arms'])


def reproduce(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(replay, CASES))


def manifest():
    previous.verify()
    disclosed.lock()
    edited.seal()
    pair.seal()
    return {name: file_hash(ROOT / name) for name in SOURCES}


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the learner, audit, or scoring settings changed after sealing')
    return file_hash(LOCK)


def report(output):
    learner = verify()
    rows = reproduce(2)
    if json.loads(json.dumps(rows)) != read_json(REPLAYS):
        raise ValueError('the disclosed engineering histories must reproduce before task selection')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, dict(learner=learner, disclosed_replays=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)
