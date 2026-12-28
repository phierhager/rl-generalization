"""Seal the portfolio and reproduce its disclosed engineering histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import discovery_reset_scope_study as scope
from wide_transfer import scoped_feedback_portfolio as portfolio
from wide_transfer.verify import ROOT


LOCK = ROOT/'wide_transfer/scoped-feedback-learner-lock.json'
REPLAYS = ROOT/'wide_transfer/scoped-feedback-seal-replays.json'
SOURCES = ('WIDE_TRANSFER_SCOPED_FEEDBACK_FREEZE.md', '.github/workflows/wide-transfer-scoped-feedback-freeze.yml',
           '.github/workflows/wide-transfer-scoped-feedback-external.yml', 'wide_transfer/scoped_feedback_portfolio.py',
           'wide_transfer/scoped_feedback_external_study.py', 'wide_transfer/verify_scoped_feedback_portfolio.py',
           'wide_transfer/scoped-feedback-seal-replays.json', 'wide_transfer/live-coherent-feedback-lock.json',
           'wide_transfer/live-coherent-feedback-verdict.json', 'wide_transfer/live-coherent-feedback-signed-sources.csv',
           'wide_transfer/discovery-reset-scope-lock.json', 'wide_transfer/live-transition-credit-external-lock.json',
           'wide_transfer/interventional_motion_external_headroom.py')
DISCLOSED = scope.panel
PANEL = portfolio.Evaluation('disclosed-scoped-feedback-seal',DISCLOSED.FAMILIES,DISCLOSED.regimes,scope.Episodes,
                             DISCLOSED.reference,DISCLOSED.witness,DISCLOSED.floor,DISCLOSED.raw_return,DISCLOSED.ceiling,
                             nominations=DISCLOSED.NOMINATIONS)
CASES = tuple((family,law,2001999) for family in sorted(DISCLOSED.FAMILIES) for law in DISCLOSED.regimes(family))


def replay(identity):
    row = PANEL.case(*identity)
    wire = (json.dumps(row,sort_keys=True,separators=(',', ':'),allow_nan=False)+'\n').encode()
    return dict(identity=identity,sha256=sha256(wire).hexdigest(),arms=row['arms'])


def reproduce(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(replay,CASES))


def manifest():
    return {name:file_hash(ROOT/name) for name in SOURCES}


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('a sealed learner, threshold, or evaluation source changed')
    return file_hash(LOCK)


def report(output):
    signature = verify()
    rows = reproduce(2)
    if json.loads(json.dumps(rows)) != read_json(REPLAYS):
        raise ValueError('the disclosed engineering histories must reproduce before new task selection')
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,dict(learner=signature,disclosed_replays=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    report(parser.parse_args().output)
