"""Reproduce the integrated timing learner before evaluating unseen task mechanisms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import adaptive_history_external_panel as adaptive
from wide_transfer import budgeted_transition_study as quota
from wide_transfer import causal_timing_external_study as study
from wide_transfer import composed_feedback_external_panel as composed
from wide_transfer import delayed_numeric_planning_study as delayed
from wide_transfer import intervention_timing_study as response
from wide_transfer import structured_history_external_panel as structured
from wide_transfer import validated_structure_external_panel as latest
from wide_transfer import verify_validated_structure as predecessor
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/causal-timing-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/causal-timing-seal-replays.json'
SOURCES = (
    'WIDE_TRANSFER_CAUSAL_TIMING_FREEZE.md',
    '.github/workflows/wide-transfer-causal-timing-freeze.yml',
    '.github/workflows/wide-transfer-causal-timing-external.yml',
    'wide_transfer/causal_timing_external_study.py',
    'wide_transfer/causal_timing_portfolio.py',
    'wide_transfer/verify_causal_timing.py',
    'wide_transfer/causal-timing-seal-replays.json',
    'wide_transfer/validated-structure-learner-lock.json',
    'wide_transfer/validated-structure-external-lock.json',
    'wide_transfer/budgeted-transition-lock.json',
    'wide_transfer/budgeted-transition-verdict.json',
    'wide_transfer/delayed-numeric-planning-lock.json',
    'wide_transfer/delayed-numeric-planning-verdict.json',
    'wide_transfer/intervention-timing-memory-lock.json',
    'wide_transfer/intervention-timing-memory-verdict.json',
)

PANELS = {family: design.PANEL for design in (latest, structured, adaptive, composed) for family in design.FAMILIES}
CASES = tuple((family, law, 2022399) for family in sorted(latest.FAMILIES)
              for law in latest.regimes(family)) + (
                  (structured.tasks.THERMAL, 'objective', 2022399),
                  (structured.tasks.SCHEDULE, 'actions', 2022399),
                  (adaptive.tasks.CHECKSUM, 'dynamics', 2022399),
                  (adaptive.tasks.BEARING, 'objective', 2022399),
                  (composed.tasks.STACK, 'dynamics', 2022399),
                  (composed.tasks.RAIL, 'dynamics', 2022399),
              )


def replay(identity):
    row = study.compare(PANELS[identity[0]], identity)
    wire = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    return dict(identity=identity, sha256=sha256(wire).hexdigest(), arms=row['arms'])


def reproduce(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(replay, CASES))


def manifest():
    predecessor.verify()
    latest.lock()
    quota.seal()
    delayed.seal()
    response.seal()
    return {name: file_hash(ROOT / name) for name in SOURCES}


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered timing learner and comparison settings must match the seal')
    return file_hash(LOCK)


def report(output):
    learner = verify()
    rows = reproduce(2)
    if json.loads(json.dumps(rows)) != read_json(REPLAYS):
        raise ValueError('the disclosed engineering evidence must reproduce before new family selection')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, dict(learner=learner, disclosed_replays=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)
