"""Reproduce disclosed inventory admission and recertification before external selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from confirmatory.study import file_hash, read_json, write_csv, write_json
from wide_transfer import checked_inventory_effects as effects
from wide_transfer import checked_inventory_policy as controller
from wide_transfer import checked_inventory_readout as readout
from wide_transfer import live_action_history_scope_transfer_external as disclosed
from wide_transfer import live_checked_inventory_scope_runner as inventory
from wide_transfer import live_checked_state_scope_transfer_external as prior
from wide_transfer import live_inventory_scope_transfer_runner as study
from wide_transfer.verify import ROOT

BASE = 'live-inventory-scope-transfer'
LOCK = ROOT / f'wide_transfer/{BASE}-learner-lock.json'
FIXTURES = tuple(ROOT / f'wide_transfer/{BASE}-{suffix}' for suffix in
                 ('engineering.csv', 'engineering-cells.csv', 'engineering-verdict.json'))
PREVIOUS = 'wide_transfer/live-checked-state-scope-transfer-external-verification.json'
CASES = tuple((case['task'], case['law']) for case in disclosed.matrix(1))
SOURCES = (
    'WIDE_TRANSFER_LIVE_INVENTORY_SCOPE_FREEZE.md', f'.github/workflows/wide-transfer-{BASE}-freeze.yml',
    'wide_transfer/verify_live_inventory_scope_freeze.py', 'wide_transfer/live_inventory_scope_transfer_runner.py',
    'wide_transfer/live_checked_inventory_scope_runner.py', 'wide_transfer/checked_inventory_terminal_return.py',
    'wide_transfer/checked_inventory_policy.py', 'wide_transfer/checked_inventory_readout.py',
    'wide_transfer/checked_inventory_effects.py', 'wide_transfer/checked_inventory_repair.py',
    'confirmatory/requirements-core.txt', 'wide_transfer/recurrent-replication-native-requirements.txt',
    'wide_transfer/readout-boundary-native-requirements.txt', 'wide_transfer/repeated-readout-external-native-requirements.txt',
    'wide_transfer/renewal-readout-native-requirements.txt', 'wide_transfer/guarded-native-requirements.txt', PREVIOUS,
    *(path.relative_to(ROOT).as_posix() for path in FIXTURES),
)


def manifest():
    previous = read_json(ROOT / PREVIOUS)
    if (previous['registration'] != prior.lock() or previous['shards'] != 240
            or previous['matched_draws'] != 30720 or previous['histories'] != previous['byte_exact']):
        raise ValueError('require the completely authenticated earlier held-out study')
    return dict(prior_registration=previous['registration'], prior_report=previous['report_sha256'],
                arms=list(study.ARMS), namespace=study.NAMESPACE, engineering=study.ENGINEERING,
                first_draw=study.DRAWS[0], last_draw=study.DRAWS[-1], shards=study.SHARDS,
                cases=CASES, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    expected = manifest()
    expected['cases'] = [list(case) for case in CASES]
    if read_json(LOCK) != expected:
        raise ValueError('the inventory learner, engineering evidence or scorer differs from the frozen sources')
    return file_hash(LOCK)


def measure(identity):
    row = study.evaluate_case(disclosed.__name__, identity)
    records = []
    for arm, trace in row['arms'].items():
        if trace.get('paid_loss') or trace.get('scope_failure'):
            raise ValueError('the reserved run must preserve the paid floor and declared intervention scope')
        payload = json.dumps(trace, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        records.append(dict(family=row['family'], law=row['law'], draw=row['draw'], arm=arm,
                            digest=sha256(payload).hexdigest(), spent=trace['spent']))
    return records, [study.cell(disclosed, (row,), arm) for arm in study.ARMS]


def roundtrip():
    layout = readout.Layout(idle=3, unit=29, radix=3, axes=2, budget=2, phases=2)
    effects_by_role = {(0, 0, 0): ((1, 1, 0),), (0, 1, 1): ((1, 0, 1),)}
    model = effects.KnownEffects(layout, (1, 2), effects_by_role)
    words = [layout.encode(readout.Reading(0, 0, (0, 0), 2)),
             layout.encode(readout.Reading(0, 1, (1, 0), 1))]
    for scope in (None, frozenset(words)):
        plans = controller.InventoryPlans(model, 0, scope)
        actor = inventory.parent.learner.live.DeadlineController(controller.InventoryPolicy(plans, {0: (1, 1)}, -1))
        wire = inventory.executable(actor)
        restored = inventory.restore(None, SimpleNamespace(fallback=-1), 10, json.loads(json.dumps(wire)))
        if inventory.executable(restored) != wire:
            raise ValueError('the inventory stock scopes and checked effects must survive serialization')
        left, right = (policy.representation.start((layout.idle,)) for policy in (actor, restored))
        left, right = (policy.representation.advance(state, 0, (words[0],))
                       for policy, state in ((actor, left), (restored, right)))
        for index, command in enumerate((1, 2)):
            if left != right or actor.action(left, 9-index) != command or restored.action(right, 9-index) != command:
                raise ValueError('the restored program must reproduce the checked stock decisions')
            if index == 0:
                left, right = (policy.representation.advance(state, command, (words[1],))
                               for policy, state in ((actor, left), (restored, right)))


def build(output, workers):
    roundtrip()
    output.mkdir(parents=True, exist_ok=True)
    histories, cells = [], []
    identities = [(family, law, study.ENGINEERING) for family, law in CASES]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for records, scores in executor.map(measure, identities):
            histories.extend(records)
            cells.extend(scores)
    if not any(cell['arm'] == study.PRIMARY and cell['inventory_final_fresh_checked'] for cell in cells):
        raise ValueError('the reserved case must exercise independent post-edit inventory certification')
    paths = [output / path.name for path in FIXTURES]
    write_csv(paths[0], histories)
    write_csv(paths[1], cells)
    write_json(paths[2], study.verdict(disclosed, cells))
    return paths


def hosted(output, workers):
    registration = lock()
    paths = build(output, workers)
    hashes = [file_hash(path) for path in paths]
    if hashes != [file_hash(path) for path in FIXTURES]:
        raise ValueError('the hosted build must reproduce the inventory learner and scorer exactly')
    write_json(output / 'learner.json', dict(registration=registration, arms=list(study.ARMS),
                                             histories=len(CASES), arm_records=len(CASES)*len(study.ARMS),
                                             fixtures=dict(zip((path.name for path in FIXTURES), hashes, strict=True))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--seal', action='store_true')
    action.add_argument('--fixture', type=Path)
    action.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.seal:
        write_json(LOCK, manifest())
        print(lock())
    elif args.fixture:
        build(args.fixture, args.workers)
    else:
        hosted(args.output, args.workers)
