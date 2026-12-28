"""Reproduce the frozen history and planning portfolio before selecting new tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import adaptive_history_external_study as study
from wide_transfer import composed_feedback_external_panel as disclosed
from wide_transfer import live_composed_feedback_study as development
from wide_transfer import live_pending_event_study as ordered
from wide_transfer import planned_pressure_study as pressure
from wide_transfer import terminal_evidence_study as terminal
from wide_transfer import verify_composed_feedback as predecessor
from wide_transfer.verify import ROOT


LOCK = ROOT/'wide_transfer/adaptive-history-learner-lock.json'
REPLAYS = ROOT/'wide_transfer/adaptive-history-seal-replays.json'
SOURCES = ('WIDE_TRANSFER_ADAPTIVE_HISTORY_FREEZE.md', '.github/workflows/wide-transfer-adaptive-history-freeze.yml',
           '.github/workflows/wide-transfer-adaptive-history-external.yml', 'wide_transfer/adaptive_history_external_study.py',
           'wide_transfer/verify_adaptive_history_planning.py','wide_transfer/adaptive_history_planning.py',
           'wide_transfer/adaptive-history-seal-replays.json','wide_transfer/composed-feedback-learner-lock.json',
           'wide_transfer/composed-feedback-external-lock.json','wide_transfer/live-pending-event-lock.json',
           'wide_transfer/live-pending-event-verdict.json','wide_transfer/terminal-evidence-planning-lock.json',
           'wide_transfer/terminal-evidence-planning-verdict.json','wide_transfer/terminal_evidence_planning.py',
           'wide_transfer/pending_event_roles.py','wide_transfer/interventional_motion_external_headroom.py',
           'wide_transfer/planned-pressure-lock.json','wide_transfer/planned-pressure-verdict.json')
EXTRA = ((development.INTERLOCK,'dynamics'), (development.INTERLOCK,'observation'),
         (development.RELAY,'dynamics'), (development.RELAY,'observation'), (development.RESERVOIR,'objective'))
CASES = tuple((family,law,2010299) for family in sorted(disclosed.FAMILIES) for law in disclosed.regimes(family)) + tuple(
                 (family,law,2010299) for family,law in EXTRA)


def replay(identity):
    panel = disclosed.PANEL if identity[0] in disclosed.FAMILIES else development.PANEL
    row = study.compare(panel,identity)
    wire = (json.dumps(row,sort_keys=True,separators=(',', ':'),allow_nan=False)+'\n').encode()
    return dict(identity=identity,sha256=sha256(wire).hexdigest(),arms=row['arms'])


def reproduce(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(replay,CASES))


def manifest():
    predecessor.verify()
    terminal.seal()
    ordered.seal()
    pressure.seal()
    return {name:file_hash(ROOT/name) for name in SOURCES}


def verify():
    if read_json(LOCK)!=manifest():
        raise ValueError('the learner, clocks or acceptance criteria changed after sealing')
    return file_hash(LOCK)


def report(output):
    signature = verify()
    rows = reproduce(2)
    if json.loads(json.dumps(rows))!=read_json(REPLAYS):
        raise ValueError('the disclosed engineering evidence must reproduce before new task selection')
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,dict(learner=signature,disclosed_replays=rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    report(parser.parse_args().output)
