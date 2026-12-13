"""Reproduce disclosed portfolio cases before any external family inspection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import evidence_selected_representation_study as preceding
from wide_transfer import interventional_motion_external_panel as tasks
from wide_transfer import observed_effect_portfolio as portfolio
from wide_transfer.verify import ROOT


LOCK = ROOT/'wide_transfer/observed-effect-portfolio-learner-lock.json'
REPLAYS = ROOT/'wide_transfer/observed-effect-portfolio-freeze-replays.json'
SOURCES = ('WIDE_TRANSFER_OBSERVED_EFFECT_FREEZE.md', '.github/workflows/wide-transfer-observed-effect-portfolio-freeze.yml',
           '.github/workflows/wide-transfer-observed-effect-external.yml', 'wide_transfer/observed_effect_external_study.py',
           'wide_transfer/observed_effect_portfolio.py', 'wide_transfer/numeric_feedback_candidate.py',
           'wide_transfer/numeric_feedback_intervention_development.py', 'wide_transfer/numerical_action_effect_diagnostic.py',
           'wide_transfer/verify_observed_effect_portfolio.py', 'wide_transfer/observed-effect-portfolio-freeze-replays.json',
           'wide_transfer/evidence-selected-representation-panel-verdict.json',
           'wide_transfer/numeric-feedback-event-development.jsonl')
NAMESPACE = 'disclosed-observed-effect-portfolio'
PANEL = portfolio.Evaluation(NAMESPACE, tasks.FAMILIES, tasks.regimes, tasks.Episodes,
                             tasks.reference, tasks.witness, tasks.floor, tasks.raw_return,
                             tasks.ceiling, nominations=tasks.NOMINATIONS)
CASES = (*((family, law, 1960999) for family in tasks.FAMILIES for law in tasks.regimes(family)),
         (tasks.WELD, 'dynamics', 1960994), (tasks.WELD, 'objective', 1960994),
         (tasks.WELD, 'observation', 1960994), (tasks.CONTRACTS, 'objective', 1960994))


def replay(identity):
    row = PANEL.case(*identity)
    portfolio.validate(PANEL, row, identity)
    raw = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    primary = row['arms'][portfolio.PRIMARY]
    final = primary.get('scores', {}).get('final', {})
    return dict(family=identity[0], law=identity[1], draw=identity[2], sha256=sha256(raw).hexdigest(),
                refused=primary['refused'], numerical_active=final.get('numerical_active'),
                offers=[score['offered_value'] for score in primary.get('scores', {}).values()])


def reproduce(workers=3):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(replay, CASES))


def manifest():
    return dict(predecessor=preceding.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def verify():
    if read_json(LOCK) != manifest():
        raise ValueError('the observed-effect portfolio freeze changed')
    return file_hash(LOCK)


def report(output):
    signature = verify()
    actual = reproduce(workers=2)
    if actual != read_json(REPLAYS):
        raise ValueError('a disclosed portfolio replay no longer reproduces the frozen commitment')
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, dict(learner=signature, disclosed_replays=actual))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)
