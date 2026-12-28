"""Reproduce the combined portfolio before selecting any external task."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import causal_timing_external_panel as queue
from wide_transfer import circular_field_feedback_study as geometry
from wide_transfer import exclusive_preview_external_panel as tracking
from wide_transfer import report_role_rebinding_study as reports
from wide_transfer import source_geometry_external_study as study
from wide_transfer import validated_structure_external_panel as elastic
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/source-geometry-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/source-geometry-seal-replays.json'
SOURCES = (
    'WIDE_TRANSFER_SOURCE_GEOMETRY_FREEZE.md',
    '.github/workflows/wide-transfer-source-geometry-freeze.yml',
    '.github/workflows/wide-transfer-source-geometry-external.yml',
    'wide_transfer/source_activity_rebinding.py',
    'wide_transfer/source_geometry_portfolio.py',
    'wide_transfer/source_geometry_external_study.py',
    'wide_transfer/verify_source_geometry.py',
    'wide_transfer/source-geometry-seal-replays.json',
    'wide_transfer/report-role-rebinding-lock.json',
    'wide_transfer/report-role-rebinding-verdict.json',
    'wide_transfer/circular-field-feedback-lock.json',
    'wide_transfer/circular-field-feedback-verdict.json',
)

DRAW = 2030199
PANELS = {**dict.fromkeys(reports.FAMILIES, reports.PANEL), geometry.TRACK: tracking.PANEL,
          geometry.ELASTIC: elastic.PANEL, queue.tasks.POLLING: queue.PANEL}
CASES = (
    *((family, law, DRAW) for family in sorted(reports.FAMILIES) for law in reports.regimes(family)),
    *((geometry.TRACK, law, DRAW) for law in tracking.regimes(geometry.TRACK)),
    *((geometry.ELASTIC, law, DRAW) for law in ('stationary', 'objective', 'observation', 'misdirected')),
    (queue.tasks.POLLING, 'dynamics', DRAW),
    (queue.tasks.POLLING, 'actions', DRAW),
)


def replay(identity):
    row = study.compare(PANELS[identity[0]], identity)
    encoded = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    return dict(identity=identity, sha256=sha256(encoded).hexdigest(), arms=row['arms'])


def reproduce(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(replay, CASES))


def manifest():
    reports.lock()
    geometry.seal()
    for design in (tracking, elastic, queue):
        design.lock()
    return {name: file_hash(ROOT / name) for name in SOURCES}


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the combined portfolio or frozen evaluation has changed')
    return file_hash(LOCK)


def report(output):
    learner = verify()
    rows = reproduce(2)
    if json.loads(json.dumps(rows)) != read_json(REPLAYS):
        raise ValueError('the hosted learner must reproduce the disclosed histories before task selection')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, dict(learner=learner, disclosed_replays=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)
