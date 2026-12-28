"""Seal the learner and scoring rules with disclosed proofs before selecting families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import composable_effect_external_panel as ranking
from wide_transfer import observed_effect_external_panel as sampling
from wide_transfer import readout_response_window_study as study
from wide_transfer.verify import ROOT


LOCK = ROOT/'wide_transfer/readout-response-window-learner-lock.json'
REPLAYS = ROOT/'wide_transfer/readout-response-window-freeze-replays.json'
SOURCES = (
    'WIDE_TRANSFER_READOUT_RESPONSE_WINDOW_FREEZE.md',
    '.github/workflows/wide-transfer-readout-response-window-freeze.yml',
    '.github/workflows/wide-transfer-readout-response-window-external.yml',
    'wide_transfer/readout_response_window.py',
    'wide_transfer/tests/test_readout_response_window.py',
    'wide_transfer/readout_response_window_study.py',
    'wide_transfer/verify_readout_response_window.py',
    'wide_transfer/readout-response-window-freeze-replays.json',
    'wide_transfer/live-readout-timing-lock.json',
    'wide_transfer/readout-decision-selection-lock.json',
    'wide_transfer/composable-effect-external-lock.json',
    'wide_transfer/interventional_motion_external_headroom.py',
)
PANELS = {}
for panel, families in ((ranking, (ranking.MEMORY_FAMILY, ranking.REFUSAL)),
                        (sampling, (sampling.MEMORY_FAMILY, sampling.NUMERICAL_FAMILY))):
    evaluation = study.Evaluation('disclosed-response-window:seal:v1', panel.FAMILIES, panel.regimes, panel.Episodes,
                                  panel.reference, panel.witness, panel.floor, panel.raw_return, panel.ceiling,
                                  nominations=panel.NOMINATIONS)
    PANELS.update({family:(panel, evaluation) for family in families})
CASES = tuple((family, law, 1973999) for family, (panel, _) in PANELS.items() for law in panel.regimes(family))


def replay(identity):
    _, evaluation = PANELS[identity[0]]
    row = evaluation.case(*identity)
    raw = (json.dumps(row, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n').encode()
    arms = {arm:dict(refused=record['refused'], spent=record['spent'],
                     offered={phase:score['offered_value'] for phase,score in record.get('scores', {}).items()})
            for arm, record in row['arms'].items()}
    return dict(identity=identity, sha256=sha256(raw).hexdigest(), arms=arms)


def reproduce(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(replay, CASES))


def manifest():
    return {name:file_hash(ROOT/name) for name in SOURCES}


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the response-window learner or its preregistered scoring changed')
    return file_hash(LOCK)


def report(output):
    signature = verify()
    rows = reproduce(2)
    if json.loads(json.dumps(rows)) != read_json(REPLAYS):
        raise ValueError('a protected disclosed replay differed from its sealed commitment')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, dict(learner=signature, disclosed_replays=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)
