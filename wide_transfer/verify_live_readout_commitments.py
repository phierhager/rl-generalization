"""Independently replay the online learner before selecting external tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import live_readout_commitment_study as study
from wide_transfer import readout_response_window_external_panel as disclosed
from wide_transfer.verify import ROOT


LOCK = ROOT/'wide_transfer/live-readout-commitment-learner-lock.json'
REPLAYS = ROOT/'wide_transfer/live-readout-commitment-seal-replays.json'
SOURCES = (
    'WIDE_TRANSFER_LIVE_READOUT_COMMITMENT_FREEZE.md',
    '.github/workflows/wide-transfer-live-readout-commitment-freeze.yml',
    '.github/workflows/wide-transfer-live-readout-commitment-external.yml',
    'wide_transfer/live_readout_commitments.py',
    'wide_transfer/live_readout_commitment_study.py',
    'wide_transfer/verify_live_readout_commitments.py',
    'wide_transfer/live-readout-commitment-seal-replays.json',
    'wide_transfer/readout_commitment_search.py',
    'wide_transfer/readout-commitment-search-lock.json',
    'wide_transfer/readout-response-window-learner-lock.json',
    'wide_transfer/readout-response-window-external-lock.json',
    'wide_transfer/recurrent_screen_study.py',
    'wide_transfer/interventional_motion_external_headroom.py',
)
PANEL = study.Evaluation('disclosed-live-commitment-seal', disclosed.FAMILIES, disclosed.regimes,
                         disclosed.Episodes, disclosed.reference, disclosed.witness, disclosed.floor,
                         disclosed.raw_return, disclosed.ceiling, nominations=disclosed.NOMINATIONS)
CASES = tuple((family,law,1978999) for family in disclosed.FAMILIES for law in disclosed.regimes(family))


def replay(identity):
    row = PANEL.case(*identity)
    wire = (json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    arms = {arm:dict(refused=record['refused'],spent=record['spent'],
                     offered={phase:score['offered_value'] for phase,score in record.get('scores',{}).items()})
            for arm,record in row['arms'].items()}
    return dict(identity=identity, sha256=sha256(wire).hexdigest(), arms=arms)


def reproduce(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(replay,CASES))


def manifest():
    return {name:file_hash(ROOT/name) for name in SOURCES}


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('a sealed learner, threshold or external qualification workflow changed')
    return file_hash(LOCK)


def report(output):
    signature = verify()
    rows = reproduce(2)
    if json.loads(json.dumps(rows)) != read_json(REPLAYS):
        raise ValueError('the authenticated engineering records changed')
    output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,dict(learner=signature,disclosed_replays=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    report(parser.parse_args().output)
