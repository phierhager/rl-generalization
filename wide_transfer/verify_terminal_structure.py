"""Authenticate the learner and its scorer before held-out task selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import live_terminal_repair_study as repair
from wide_transfer import persistent_report_external_panel as reports
from wide_transfer import source_geometry_external_panel as geometry
from wide_transfer import terminal_structure_external_study as study
from wide_transfer.verify import ROOT


LOCK = ROOT/'wide_transfer/terminal-structure-learner-lock.json'
REPLAYS = ROOT/'wide_transfer/terminal-structure-seal-replays.json'
SOURCES = (
    'WIDE_TRANSFER_TERMINAL_STRUCTURE_FREEZE.md',
    '.github/workflows/wide-transfer-terminal-structure-freeze.yml',
    '.github/workflows/wide-transfer-terminal-structure-external.yml',
    'wide_transfer/terminal_structure_portfolio.py', 'wide_transfer/terminal_structure_external_study.py',
    'wide_transfer/verify_terminal_structure.py', 'wide_transfer/terminal-structure-seal-replays.json',
    'wide_transfer/live-terminal-repair-lock.json', 'wide_transfer/live-terminal-repair-verdict.json',
    'wide_transfer/source-geometry-learner-lock.json', 'wide_transfer/source-geometry-external-lock.json',
)

DRAW = 2037959
DESIGNS = {
    geometry.tasks.RESERVE: geometry, geometry.tasks.ROTORS: geometry, geometry.tasks.SWITCHBOARD: geometry,
    reports.tasks.PARITY: reports, reports.tasks.TELEMETRY: reports, geometry.REFUSAL: geometry,
}
CASES = (*((family, law, DRAW) for family in sorted(DESIGNS) for law in DESIGNS[family].regimes(family)),
         (geometry.tasks.RESERVE, 'objective', 20376001))


def replay(identity):
    result = study.compare(DESIGNS[identity[0]].PANEL, identity)
    encoded = (json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    return dict(identity=identity, sha256=sha256(encoded).hexdigest(), arms=result['arms'])


def reproduce(workers=2):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(replay, CASES))


def manifest():
    geometry.lock()
    reports.lock()
    repair.seal()
    return {name: file_hash(ROOT/name) for name in SOURCES}


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the terminal discovery portfolio or the preregistered scorer changed')
    return file_hash(LOCK)


def report(output):
    learner = verify()
    rows = reproduce()
    if json.loads(json.dumps(rows)) != read_json(REPLAYS):
        raise ValueError('the hosted engineering histories must match before task selection')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, dict(learner=learner, disclosed_replays=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)
