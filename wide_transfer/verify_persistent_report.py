"""Reproduce the report-filter portfolio before selecting held-out tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import causal_timing_external_panel as timing
from wide_transfer import exclusive_preview_external_panel as current
from wide_transfer import persistent_report_external_study as study
from wide_transfer import persistent_report_filter_study as development
from wide_transfer import readout_recovery_external_panel as earlier
from wide_transfer import scoped_feedback_portfolio as portfolio
from wide_transfer import validated_structure_external_panel as numeric
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/persistent-report-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/persistent-report-seal-replays.json'
SOURCES = (
    'WIDE_TRANSFER_PERSISTENT_REPORT_FREEZE.md',
    '.github/workflows/wide-transfer-persistent-report-freeze.yml',
    '.github/workflows/wide-transfer-persistent-report-external.yml',
    'wide_transfer/persistent_report_external_study.py',
    'wide_transfer/persistent_report_portfolio.py',
    'wide_transfer/persistent_report_filter.py',
    'wide_transfer/verify_persistent_report.py',
    'wide_transfer/persistent-report-seal-replays.json',
    'wide_transfer/persistent-report-filter-lock.json',
    'wide_transfer/persistent-report-filter-verdict.json',
    'wide_transfer/exclusive-preview-external-lock.json',
    'wide_transfer/exclusive-preview-external-panel-verdict.json',
)

DRAW = 2026199
CALIBRATION = earlier.MEMORY_FAMILY
CALIBRATION_PANEL = portfolio.Evaluation(
    'disclosed-calibration-filter', {CALIBRATION: earlier.FAMILIES[CALIBRATION]}, earlier.regimes,
    development.episodes, earlier.reference, earlier.witness, earlier.floor, earlier.raw_return, earlier.ceiling,
    nominations={CALIBRATION: 'objective'},
)
PANELS = {family: design.PANEL for design in (current, timing, numeric) for family in design.FAMILIES}
PANELS[CALIBRATION] = CALIBRATION_PANEL
CASES = tuple((family, law, DRAW) for family in sorted(current.FAMILIES) for law in current.regimes(family)) + tuple(
    (CALIBRATION, law, DRAW) for law in earlier.regimes(CALIBRATION)
) + (
    (timing.tasks.POLLING, 'dynamics', DRAW), (timing.tasks.POLLING, 'observation', DRAW),
    (timing.tasks.MATCHING, 'actions', DRAW), (timing.tasks.CHARGE, 'objective', DRAW),
    (numeric.tasks.FLEXURE, 'objective', DRAW), (numeric.tasks.INTERVALS, 'actions', DRAW),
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
        raise ValueError('the report filter or frozen qualification changed')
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
