"""Round-trip disclosed traces and their independent failure-allocation receipts."""

import argparse
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

from wide_transfer import recurrent_failure_budget_development as learner, recurrent_option_panel as panel
from wide_transfer.recurrent_failure_budget_receipts import verify
from wide_transfer.recurrent_service_online import ARMS
from wide_transfer.reset_receipt_development import authenticated_pair


def encode(receipt):
    return json.dumps(receipt, sort_keys=True, separators=(',', ':'), ensure_ascii=True)


def rejects(receipt, inputs, path, replacement):
    edited = deepcopy(receipt)
    parent, index = edited[path[0]][path[1]], path[2]
    parent[index] = replacement
    try:
        verify(edited, *inputs)
    except ValueError:
        return
    raise ValueError(f'altered {path[0]} passed independent replay')


def run(world, family, law, seed, risks, after):
    receipt = learner.run(world, panel.reference(world), seed, panel.enforced_floor(family, law),
                          lambda _trial: world.raw, ARMS[-1], limits=risks, after_loss=after)
    encoded = encode(receipt)
    restored = json.loads(encoded)
    inputs = world.pressure_capability(), world.baseline, world.interface.horizon+1, seed, risks, after
    verify(restored, *inputs)
    if restored.get('reset_receipts'):
        rejects(restored, inputs, ('release_probability', 1, 1), 0.)
        rejects(restored, inputs, ('reset_receipts', 0, 3), 'invalid-requested-mode')
    for index, (_, cause) in enumerate(restored.get('alarms', ())):
        if cause != 'contract':
            rejects(restored, inputs, ('alarms', index, 1), 'unexpected-alarm')
            break
    return receipt, sha256(encoded.encode('ascii')).hexdigest()


def ordinary(family, law, arm):
    method, risks, after_loss = arm
    seed = f'failure-budget-engineering:{family}:{law}:{method}'
    world = panel.Episodes(family, law, 31000, seed)
    try:
        receipt, digest = run(world, family, law, seed, risks, after_loss)
    finally:
        world.close()
    return dict(family=family, law=law, method=method, sha256=digest, refused=receipt['refused'], spent=receipt['spent'],
                service=len(receipt.get('reset_receipts', ())))


def bad_delivery(reference_first):
    family, law = 'reactor_recycle', 'stationary'
    seed = f'failure-budget-mode-engineering:{reference_first}'
    world = panel.Episodes(family, law, 0, seed)
    delivered, commands = [], []

    def corrupt(native, reader, reference, candidate, mode, reference_order, score, floor):
        inputs = native, reader, reference, candidate, mode, reference_order, score, floor
        if delivered or mode == 'ordinary' or bool(reference_order) != reference_first:
            return authenticated_pair(*inputs)
        reset, step = native.reset, native.step

        def invalid_reset():
            promised = native.forced
            native.forced = (False, True) if promised != (False, True) else (True, False)
            try:
                observation = reset()
                delivered.append(native.pressure_mode_verified(mode))
                return observation
            finally:
                native.forced = promised

        def observed_step(command):
            commands.append(command)
            return step(command)

        with patch.object(native, 'reset', invalid_reset), patch.object(native, 'step', observed_step):
            return authenticated_pair(*inputs)

    try:
        with patch.object(learner, 'authenticated_pair', corrupt):
            receipt, digest = run(world, family, law, seed, learner.METHODS[-1][1], True)
        if (delivered != [False] or commands != [world.interface.fallback]
                or receipt['alarms'][-1][1] != 'mode_mismatch' or receipt['timeline'][-1][1] is not None
                or receipt['paid_losses'] or receipt['operational_losses']):
            raise ValueError('a planted invalid reset must retreat and end all releases')
        return dict(reference_first=reference_first, sha256=digest, invalid_task_commands=0, alarm=receipt['alarms'][-1])
    finally:
        world.close()


def report(output):
    rows = [ordinary(family, law, arm) for family in panel.FAMILIES for law, arm in product(panel.regimes(family), learner.METHODS)]
    invalid = [bad_delivery(reference_first) for reference_first in (False, True)]
    output.write_text(json.dumps(dict(ordinary=rows, invalid_reset=invalid), indent=2, sort_keys=True)+'\n', encoding='utf-8')
    print(f'{len(rows)} disclosed round trips and both invalid reset orders verified', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    report(parser.parse_args().output)
