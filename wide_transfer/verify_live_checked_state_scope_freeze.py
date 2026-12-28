"""Reproduce the live checked-state learner before selecting its external families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import checked_cyclic_repair as repair
from wide_transfer import cyclic_readout_development as reserve
from wide_transfer import live_action_history_scope_transfer_external as previous
from wide_transfer import live_checked_state_scope_runner as study
from wide_transfer import live_replicated_scope_transfer_external as disclosed
from wide_transfer import local_scope_checked_state as protected
from wide_transfer import verify_live_action_history_scope_freeze as baseline
from wide_transfer.scope_monitor_tasks import KEEP
from wide_transfer.verify import ROOT


BASE = 'live-checked-state-scope-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
FIXTURES = tuple(ROOT / f'wide_transfer/{BASE}-{suffix}' for suffix in (
    'engineering.csv', 'engineering-cells.csv', 'engineering-verdict.json'))
PROTECTED_REPORT = 'wide_transfer/local-scope-checked-state-verification.json'
PROTECTED_VERDICT = 'wide_transfer/local-scope-checked-state-verdict.json'
LIVE_REPORT = 'wide_transfer/live-action-history-scope-transfer-external-verification.json'
SOURCES = (
    'WIDE_TRANSFER_LIVE_CHECKED_STATE_SCOPE_FREEZE.md',
    f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
    'wide_transfer/live_checked_state_scope_runner.py',
    'wide_transfer/verify_live_checked_state_scope_freeze.py',
    'wide_transfer/checked_cyclic_readout.py',
    'wide_transfer/checked_cyclic_repair.py',
    'wide_transfer/checked_cyclic_return.py',
    'wide_transfer/cyclic_additive_repair_development.py',
    'wide_transfer/cyclic_relative_credit_development.py',
    'wide_transfer/cyclic_readout_development.py',
    'wide_transfer/local_scope_checked_state.py',
    PROTECTED_REPORT, PROTECTED_VERDICT, LIVE_REPORT,
    *(p.relative_to(ROOT).as_posix() for p in FIXTURES),
)


def identities():
    return [(case['task'], case['law'], study.ENGINEERING) for case in disclosed.matrix(1)]


def manifest():
    with protected.registration():
        protected_lock = protected.support.seal()
    source, earlier = (read_json(ROOT / name) for name in (PROTECTED_REPORT, LIVE_REPORT))
    if (source['registration'] != protected_lock or source['draws'] != 1024 or source['byte_exact'] != 68
            or not read_json(ROOT / PROTECTED_VERDICT)['passed'] or earlier['registration'] != previous.lock()
            or earlier['matched_draws'] != 30720 or earlier['byte_exact'] != earlier['histories']):
        raise ValueError('require the authenticated protected success and prior live result')
    return dict(prior_learner=baseline.lock(), protected=protected_lock, protected_report=source['report_sha256'],
                live_report=earlier['report_sha256'], arms=list(study.ARMS), namespace=study.NAMESPACE,
                engineering=study.ENGINEERING, first_draw=study.DRAWS[0], last_draw=study.DRAWS[-1],
                shards=study.SHARDS, sources={path: file_hash(ROOT / path) for path in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the live checked-state learner or its scorer differs from the frozen source')
    return file_hash(LOCK)


class Reference:
    fallback = -1

    @property
    def representation(self):
        return self

    def start(self, observation):
        return observation

    def advance(self, _context, _command, observation):
        return observation

    def action(self, _context, _remaining):
        return KEEP


def roundtrip():
    episodes, commands, _ = reserve.training(disclosed.tasks.TRACK, 'stationary')
    horizon = disclosed.TASKS[disclosed.tasks.TRACK].horizon
    fitted, reward, _ = repair.fit(episodes, commands, horizon)
    if fitted is None or reward is None:
        raise ValueError('the reserved data must exercise the compact state and payoff route')
    reference = Reference()
    controller = study.learner.live.DeadlineController(study.LiveCheckedScope(study.Offer(fitted, None, reward), reference))
    wire = study.executable(controller)
    restored = study.restore(None, reference, horizon, json.loads(json.dumps(wire)))
    if study.executable(restored) != wire:
        raise ValueError('the live state certificate must preserve its transition, support and payoff evidence')
    words, commands_used, _ = episodes[-1]
    left, right = controller.representation.start(words[0]), restored.representation.start(words[0])
    for index, (command, reading) in enumerate(zip(commands_used, words[1:], strict=True)):
        remaining = horizon - index
        if left != right or controller.action(left, remaining) != restored.action(right, remaining):
            raise ValueError('the restored checked state must reproduce each logged decision')
        left = controller.representation.advance(left, command, reading)
        right = restored.representation.advance(right, command, reading)
    altered, changed_commands, _ = reserve.training(disclosed.tasks.TRACK, 'dynamics')
    repaired, transported, reused = repair.fit(altered[:16], changed_commands, horizon, fitted, reward)
    if repaired is None or not reused or transported != reward:
        raise ValueError('the engineering transfer must recover changed motion and reuse the old payoff evidence')


def measure(identity):
    row = study.evaluate_case(disclosed.__name__, identity)
    histories = []
    for arm, trace in row['arms'].items():
        if trace.get('paid_loss') or trace.get('scope_failure'):
            raise ValueError('a disclosed engineering history violated the paid floor or scope')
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
    if not any(cell['arm'] == study.PRIMARY and cell['checked_state_nominations'] for cell in cells):
        raise ValueError('the live engineering roster must nominate the checked state')
    paths = [output / path.name for path in FIXTURES]
    write_csv(paths[0], histories)
    write_csv(paths[1], cells)
    write_json(paths[2], study.verdict(disclosed, cells))
    return paths


def hosted(output, workers):
    registration = lock()
    paths = build(output, workers)
    digests = [file_hash(path) for path in paths]
    if digests != [file_hash(path) for path in FIXTURES]:
        raise ValueError('the hosted engineering must reproduce the frozen live learner')
    write_json(output / 'learner.json', dict(registration=registration, arms=list(study.ARMS),
                                             histories=len(identities()), arm_records=len(identities()) * len(study.ARMS),
                                             fixtures=dict(zip((p.name for p in FIXTURES), digests, strict=True))))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    command = cli.add_mutually_exclusive_group(required=True)
    command.add_argument('--seal', action='store_true')
    command.add_argument('--fixture', type=Path)
    command.add_argument('--output', type=Path)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
        print(lock())
    elif args.fixture:
        build(args.fixture, args.workers)
    else:
        hosted(args.output, args.workers)
