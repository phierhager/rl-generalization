"""Reproduce the complete disclosed comparison before new family selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import composable_effect_portfolio as learner
from wide_transfer import observed_effect_external_panel as disclosed
from wide_transfer.verify import ROOT


LOCK = ROOT/'wide_transfer/composable-effect-portfolio-learner-lock.json'
REPLAYS = ROOT/'wide_transfer/composable-effect-portfolio-freeze-replays.json'
SOURCES = ('WIDE_TRANSFER_COMPOSABLE_EFFECT_FREEZE.md', '.github/workflows/wide-transfer-composable-effect-portfolio-freeze.yml',
           '.github/workflows/wide-transfer-composable-effect-external.yml', 'wide_transfer/composable_effect_external_study.py',
           'wide_transfer/composable_effect_portfolio.py', 'wide_transfer/compact_readout_development.py',
           'wide_transfer/live_local_effect_development.py', 'wide_transfer/local_effect_composition.py',
           'wide_transfer/verify_composable_effect_portfolio.py',
           'wide_transfer/composable-effect-portfolio-freeze-replays.json',
           'wide_transfer/observed-effect-external-panel-verdict.json', 'wide_transfer/local-effect-development-verdict.json')
PANEL = learner.Evaluation('disclosed-composable-effects:v1', disclosed.FAMILIES, disclosed.regimes, disclosed.Episodes,
                            disclosed.reference, disclosed.witness, disclosed.floor, disclosed.raw_return, disclosed.ceiling,
                            nominations=disclosed.NOMINATIONS)
CASES = tuple((family, law, 1966600) for family in disclosed.FAMILIES for law in disclosed.regimes(family))


def replay(identity):
    row = PANEL.case(*identity)
    learner.validate(PANEL, row, identity)
    message = (json.dumps(row, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n').encode()
    final = row['arms'][learner.PRIMARY]
    return dict(identity=identity, sha256=sha256(message).hexdigest(), refused=final['refused'],
                offers={phase:score['offered_value'] for phase,score in final.get('scores', {}).items()})


def reproduce(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(replay, CASES))


def manifest():
    return dict(predecessor=disclosed.lock(), sources={name:file_hash(ROOT/name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the portfolio freeze or its preceding evidence changed')
    return file_hash(LOCK)


def report(output):
    signature = verify()
    expected = read_json(REPLAYS)
    rows = reproduce(workers=2)
    if json.loads(json.dumps(rows)) != expected:
        raise ValueError('a disclosed composable-effect engineering case did not reproduce')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, dict(learner=signature, disclosed_replays=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)
