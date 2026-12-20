"""Freeze the live action-history learner before selecting external task families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import live_action_history_scope_runner as study
from wide_transfer import live_local_scope_transfer_external as disclosed
from wide_transfer import live_replicated_scope_transfer_external as tested
from wide_transfer import local_scope_action_history as development
from wide_transfer import verify_live_replicated_scope_freeze as prior
from wide_transfer.verify import ROOT


BASE = 'live-action-history-scope-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
FIXTURES = tuple(ROOT / f'wide_transfer/{BASE}-{suffix}' for suffix in (
    'engineering.csv', 'engineering-cells.csv', 'engineering-verdict.json'))
DIAGNOSTIC = 'wide_transfer/local-scope-action-history-verification.json'
LIVE_REPORT = 'wide_transfer/live-replicated-scope-transfer-external-verification.json'
SOURCES = (
    'WIDE_TRANSFER_LIVE_ACTION_HISTORY_SCOPE_FREEZE.md',
    f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
    'wide_transfer/live_action_history_scope_runner.py',
    'wide_transfer/verify_live_action_history_scope_freeze.py',
    'wide_transfer/action_history_return_fit.py',
    'wide_transfer/local_scope_action_history.py',
    DIAGNOSTIC, LIVE_REPORT, *prior.SOURCES,
    *(path.relative_to(ROOT).as_posix() for path in FIXTURES),
)


def identities():
    return [(job['task'], job['law'], study.ENGINEERING) for job in disclosed.matrix(1)]


def manifest():
    with development.registration():
        protected = development.support.seal()
    diagnostic = read_json(ROOT / DIAGNOSTIC)
    live = read_json(ROOT / LIVE_REPORT)
    if (diagnostic['registration'] != protected or diagnostic['draws'] != 768 or diagnostic['byte_exact'] != 51
            or live['registration'] != tested.lock() or live['matched_draws'] != 30720
            or live['byte_exact'] != live['histories']):
        raise ValueError('the prospective live learner must bind the verified prior live and protected reports')
    return dict(protected=protected, diagnostic_report=diagnostic['report_sha256'], live_report=live['report_sha256'],
                arms=list(study.ARMS), namespace=study.NAMESPACE, engineering=study.ENGINEERING,
                first_draw=study.DRAWS[0], last_draw=study.DRAWS[-1], shards=study.SHARDS,
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the action-memory policy, live learner or adjudicator differs from the freeze')
    return file_hash(LOCK)


def roundtrip():
    learner = study.learner
    commands = ('left', 'right', 'hold')
    public = learner.model.PublicFeatures({11: 0, 12: 1})
    history = study.memory.ActionFeatures(public, commands)
    width = history.features(history.start(0)).size
    weights = np.arange(width * len(commands), dtype=float).reshape(width, len(commands)) / 32.
    reference = SimpleNamespace(fallback='retreat')
    candidate = learner.live.DeadlineController(study.ActionCandidate(history, weights, commands, reference, True))
    with patch.object(learner, 'Candidate', study.ActionCandidate):
        executable = learner.executable(candidate)
        restored = learner.restore(None, reference, 3, executable)
        if learner.executable(restored) != executable:
            raise ValueError('the live action-history certificate must preserve its policy parameters')
    old, new = candidate.base.actor, restored.base.actor
    first = old.advance(old.start(11), 'right', 12)
    second = new.advance(new.start(11), 'right', 12)
    if first != second or old.action(first, 2) != new.action(second, 2):
        raise ValueError('restored action memory must replay the same history and decision')


def measure(identity):
    row = study.evaluate_case(disclosed.__name__, identity)
    histories = []
    for arm, trace in row['arms'].items():
        payload = json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        histories.append(dict(family=row['family'], law=row['law'], draw=row['draw'], arm=arm,
                              trace_sha256=sha256(payload).hexdigest(), spent=trace['spent']))
    return histories, [study.cell(disclosed, (row,), arm) for arm in study.ARMS]


def build(output, workers):
    roundtrip()
    output.mkdir(parents=True, exist_ok=True)
    histories, cells = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for exact, scored in pool.map(measure, identities()):
            histories.extend(exact)
            cells.extend(scored)
    if not any(cell['arm'] == study.PRIMARY and cell['replicated_fits'] for cell in cells):
        raise ValueError('the engineering roster must exercise the action-history fitting path')
    outputs = [output / fixture.name for fixture in FIXTURES]
    write_csv(outputs[0], histories)
    write_csv(outputs[1], cells)
    write_json(outputs[2], study.verdict(disclosed, cells))
    return outputs


def hosted(output, workers):
    registered = lock()
    digests = [file_hash(path) for path in build(output, workers)]
    if digests != [file_hash(path) for path in FIXTURES]:
        raise ValueError('the hosted engineering data must reproduce the frozen learner')
    write_json(output / 'learner.json', dict(registration=registered, arms=list(study.ARMS),
                                             histories=len(identities()), arm_records=len(identities()) * len(study.ARMS),
                                             fixtures=dict(zip((file.name for file in FIXTURES), digests, strict=True))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument('--seal', action='store_true')
    command.add_argument('--fixture', type=Path)
    command.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
        print(lock())
    elif args.fixture:
        build(args.fixture, args.workers)
    else:
        hosted(args.output, args.workers)
