"""Reproduce the matched screening receipts on previously disclosed fixtures."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from unittest.mock import patch

from wide_transfer import recurrent_option_panel as disclosed
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.lease_retention_panel import MODES
from wide_transfer.recurrent_failure_budget_smoke import bad_delivery
from wide_transfer.recurrent_option_learning import ANY
from wide_transfer.recurrent_pressure_admission_development import short_admission
from wide_transfer.recurrent_screen_evaluation import ARMS, Evaluation, verdict
from wide_transfer.recurrent_screen_study import ENGINEERING, compact, validate
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.scope_monitor_tasks import REVERSE
from wide_transfer.transport_learner import CheckedTrials


PANEL = Evaluation('disclosed-screen-engineering', disclosed.FAMILIES, disclosed.regimes, disclosed.Episodes,
                   disclosed.reference, disclosed.witness, disclosed.enforced_floor, disclosed.raw_return,
                   disclosed.ceiling)


def encode(record):
    return json.dumps(record, sort_keys=True, separators=(',', ':'))


def compare(identity):
    encoded = encode(PANEL.case(*identity))
    result = json.loads(encoded)
    validate(PANEL, result, identity)
    spec = PANEL.families[identity[0]]
    if spec.qualified:
        score = result['arms'][ARMS[-1]]['scores']['final']
        score['stages']['fit_charge'] += 1
        try:
            validate(PANEL, result, identity)
        except ValueError:
            score['stages']['fit_charge'] -= 1
        else:
            raise ValueError('a changed assessment stage passed independent verification')
    for record in result['arms'].values():
        compact(record)
    return identity, sha256(encoded.encode()).hexdigest(), PANEL.aggregate(*identity[:2], [result])


def bad_entry():
    seed = 'disclosed-screen-invalid-entry'
    world = disclosed.Episodes('reactor_recycle', 'stationary', 0, seed)
    reset, step = world.reset, world.step
    deliveries, commands = [], []

    def corrupt():
        intended = world.forced
        world.forced = (False, True) if intended != (False, True) else (True, False)
        try:
            observation = reset()
            mode = next(mode for mode, bits in MODES.items() if bits == intended)
            deliveries.append(world.pressure_mode_verified(mode))
            return observation
        finally:
            world.forced = intended

    def command(action):
        commands.append(action)
        return step(action)

    try:
        protected = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        witness = DeadlineController(disclosed.reference(world))
        proposal = (.1, 'fault-injection', ((ANY, (REVERSE,)),))
        with patch.object(world, 'reset', corrupt), patch.object(world, 'step', command):
            policy, audit = short_admission(world, protected, witness, world.pressure_capability(), proposal,
                                            world.baseline, lambda _trial: world.raw, seed, reset=authenticated_reset)
        if policy is not None or audit['status'] != 'mode_mismatch' or deliveries != [False] or commands != [world.interface.fallback]:
            raise ValueError('invalid entry evidence must retreat before issuing a task command')
        return audit
    finally:
        world.close()


def main(workers):
    roster = [(family, law, ENGINEERING) for family in disclosed.FAMILIES for law in disclosed.regimes(family)]
    if workers == 1:
        comparisons = list(map(compare, roster))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            comparisons = list(pool.map(compare, roster, chunksize=2))
    cells = []
    for identity, digest, outcomes in comparisons:
        print(*identity, digest)
        cells.extend(outcomes)
    for control in (bad_entry(), bad_delivery(False), bad_delivery(True), dict(cells=cells, verdict=verdict(cells))):
        print(sha256(encode(control).encode()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1)
    main(parser.parse_args().workers)
