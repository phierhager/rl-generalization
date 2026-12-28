"""Reproduce the compatible catalogue learner before new task selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import causal_timing_external_panel as current
from wide_transfer import exclusive_preview_external_study as study
from wide_transfer import exclusive_preview_study as development
from wide_transfer import structured_history_external_panel as structured
from wide_transfer import validated_structure_external_panel as earlier
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/exclusive-preview-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/exclusive-preview-seal-replays.json'
SOURCES = (
    'WIDE_TRANSFER_EXCLUSIVE_PREVIEW_FREEZE.md',
    '.github/workflows/wide-transfer-exclusive-preview-freeze.yml',
    '.github/workflows/wide-transfer-exclusive-preview-external.yml',
    'wide_transfer/exclusive_preview_external_study.py',
    'wide_transfer/exclusive_preview_portfolio.py',
    'wide_transfer/exclusive_preview.py',
    'wide_transfer/verify_exclusive_preview.py',
    'wide_transfer/exclusive-preview-seal-replays.json',
    'wide_transfer/exclusive-preview-lock.json',
    'wide_transfer/exclusive-preview-verdict.json',
    'wide_transfer/causal-timing-external-lock.json',
    'wide_transfer/causal-timing-external-panel-verdict.json',
)

DRAW = 2024199
PANELS = {family: design.PANEL for design in (current, earlier, structured) for family in design.FAMILIES}
CASES = tuple((family, law, DRAW) for family in sorted(current.FAMILIES) for law in current.regimes(family)) + tuple(
    (earlier.tasks.INTERVALS, law, DRAW) for law in earlier.regimes(earlier.tasks.INTERVALS)
) + (
    (earlier.tasks.FLEXURE, 'objective', DRAW),
    (earlier.tasks.LATENCY, 'dynamics', DRAW),
    (structured.tasks.SCHEDULE, 'actions', DRAW),
    (structured.tasks.THERMAL, 'objective', DRAW),
)


def replay(identity):
    row = study.compare(PANELS[identity[0]], identity)
    wire = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    return dict(identity=identity, sha256=sha256(wire).hexdigest(), arms=row['arms'])


def reproduce(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(replay, CASES))


def manifest():
    current.lock()
    development.seal()
    return {name: file_hash(ROOT / name) for name in SOURCES}


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered catalogue learner or evaluation settings changed')
    return file_hash(LOCK)


def report(output):
    learner = verify()
    rows = reproduce(2)
    if json.loads(json.dumps(rows)) != read_json(REPLAYS):
        raise ValueError('the disclosed engineering histories must match before new task selection')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, dict(learner=learner, disclosed_replays=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)
