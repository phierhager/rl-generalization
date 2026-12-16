"""Verify the integrated policy before selecting the next independent task panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import adaptive_history_external_panel as earlier
from wide_transfer import composed_feedback_external_panel as controls
from wide_transfer import projected_delayed_control_study as numerical
from wide_transfer import ready_set_composition_study as ready
from wide_transfer import structured_history_external_panel as recent
from wide_transfer import validated_structure_external_study as study
from wide_transfer import verify_structured_history as predecessor
from wide_transfer.verify import ROOT


LOCK = ROOT / 'wide_transfer/validated-structure-learner-lock.json'
REPLAYS = ROOT / 'wide_transfer/validated-structure-seal-replays.json'
SOURCES = (
    'WIDE_TRANSFER_VALIDATED_STRUCTURE_FREEZE.md',
    '.github/workflows/wide-transfer-validated-structure-freeze.yml',
    '.github/workflows/wide-transfer-validated-structure-external.yml',
    'wide_transfer/validated_structure_external_study.py',
    'wide_transfer/validated_structure_portfolio.py',
    'wide_transfer/verify_validated_structure.py',
    'wide_transfer/validated-structure-seal-replays.json',
    'wide_transfer/structured-history-learner-lock.json',
    'wide_transfer/structured-history-external-lock.json',
    'wide_transfer/ready-set-composition-lock.json',
    'wide_transfer/ready-set-composition-verdict.json',
    'wide_transfer/projected-delayed-control-lock.json',
    'wide_transfer/projected-delayed-control-verdict.json',
)

CASES = tuple((family, law, 2017399) for family in sorted(recent.FAMILIES)
              for law in recent.regimes(family)) + (
                  (earlier.tasks.CHECKSUM, 'dynamics', 2017399),
                  (earlier.tasks.BEARING, 'observation', 2017399),
                  (earlier.tasks.ASSEMBLY, 'stationary', 2017399),
                  (controls.tasks.STACK, 'dynamics', 2017399),
                  (controls.tasks.RAIL, 'objective', 2017399),
                  (controls.tasks.BOOKING, 'stationary', 2017399),
              )


def replay(identity):
    family = identity[0]
    if family in recent.FAMILIES:
        panel = recent.PANEL
    elif family in earlier.FAMILIES:
        panel = earlier.PANEL
    else:
        panel = controls.PANEL
    row = study.compare(panel, identity)
    wire = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    return dict(identity=identity, sha256=sha256(wire).hexdigest(), arms=row['arms'])


def reproduce(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(replay, CASES))


def manifest():
    predecessor.verify()
    recent.lock()
    ready.seal()
    numerical.seal()
    return {name: file_hash(ROOT / name) for name in SOURCES}


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the learner and comparison settings must reproduce the registered seal')
    return file_hash(LOCK)


def report(output):
    learner = verify()
    rows = reproduce(2)
    if json.loads(json.dumps(rows)) != read_json(REPLAYS):
        raise ValueError('the disclosed engineering evidence must reproduce before new task selection')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, dict(learner=learner, disclosed_replays=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)
