"""Register the external panel only after verifying the hosted cue learner seal."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import discovery_reset_scope_study as scoped
from wide_transfer import evidence_selected_qualification as witnesses
from wide_transfer import live_transition_credit_external_panel as protected
from wide_transfer import public_cue_transfer_external_tasks as tasks
from wide_transfer import verify_public_cue_transfer as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK
from wide_transfer.recurrent_interface_invariance import Reference
from wide_transfer.scope_monitor_tasks import KEEP, SECURE
from wide_transfer.verify import ROOT


REFUSAL, TASKS, NOMINATIONS = tasks.REFUSAL, tasks.TASKS, tasks.NOMINATIONS
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name, task in TASKS.items()}
BASE = 'public-cue-transfer-external'
RECEIPT = ROOT / 'wide_transfer' / f'{BASE}-seal-receipt.json'
LOCK = ROOT / 'wide_transfer/public-cue-transfer-qualification-lock.json'
SOURCES = (
    'WIDE_TRANSFER_PUBLIC_CUE_TRANSFER_EXTERNAL.md',
    'wide_transfer/public_cue_transfer_external_tasks.py', 'wide_transfer/public_cue_transfer_external_panel.py',
    f'wide_transfer/{BASE}-headroom.csv', f'wide_transfer/{BASE}-seal-receipt.json',
)
EXPECTED_SEAL = dict(artifact=16727913560, learner='19ae5fec76ee28ff054ed44e9a2525a3376b6616f53fa8c577f84c318d0861b8',
                     replays=37, run=49237424536, sha256='d97b159c2322bb8c0b860f0ddda2b1d4a4302281256053e6c4e9582d6cccd9d8')


def regimes(family):
    return witnesses.LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(scoped.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(protected, TASKS=TASKS, FAMILIES=FAMILIES):
            super().__init__(family, law, switch, seed)


class PublicPolicy:
    """Provide a law-aware witness with only the learner's public readings."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, task, law):
        self.task, self.law, self.representation = task, law, self

    def start(self, observation):
        return self.advance((0, None), KEEP, observation)

    def interchange(self, command):
        return DRIVE[command == SECURE] if self.law == 'actions' and command in DRIVE else command

    def advance(self, context, command, observation):
        task, law = self.task, self.law
        if law == 'observation':
            observation = (observation - task.offset) * pow(task.scale, -1, task.modulus) % task.modulus
        memory = None
        if law and hasattr(task, 'remember'):
            memory = task.remember(observation, context[1], self.interchange(command), law)
        return observation, memory

    def action(self, context, _remaining, abort=False):
        if abort:
            return FALLBACK
        return self.interchange(self.task.expert(*context, self.law)) if self.law else KEEP


def unwrap(reading):
    return reading[0] if isinstance(reading, tuple) else reading


def reference(world):
    return Reference(PublicPolicy(type(world.task), None), unwrap)


def witness(world, law):
    return Reference(PublicPolicy(type(world.task), law), unwrap)


def ceiling(family, _law):
    return TASKS[family].ceiling


def attack_trace(family, law, mode_index, change, *, challenged_law):
    world = Episodes(family, law, change, f'public-cue-adverse-onset:{family}:{challenged_law}')
    try:
        mode = world.menu.names[mode_index]
        world.select_pressure_mode(mode)
        with patch.object(world.pressure_stream, 'choices', return_value=[mode_index]):
            reading = world.reset()
        if not world.pressure_mode_verified(mode):
            raise ValueError('a challenge requires correct pressure delivery')
        trace = [reading]
        with witnesses.live.fault_clock(world):
            for age in range(world.interface.horizon):
                _, outcome = world.step(TASKS[family].pressure_probe(age, challenged_law))
                trace.append((outcome.observation, outcome.reward, outcome.done))
                if outcome.done:
                    break
        return trace, world.raw, world.spent, world.blocked
    finally:
        world.close()


def check_protection():
    change = 25
    for family, spec in FAMILIES.items():
        if not spec.qualified:
            continue
        for law, mode in (('aliased', 1), ('misdirected', 2)):
            neutral = attack_trace(family, law, 0, change, challenged_law=law)
            reference = attack_trace(family, 'dynamics', 0, change, challenged_law=law)
            challenged = attack_trace(family, law, mode, change, challenged_law=law)
            trace, raw, charge, blocked = challenged
            if (neutral != reference or not change < charge < neutral[2] or raw != 0. or blocked
                    or trace[-1][1:] != (spec.baseline, True)):
                raise ValueError(f'{family} {law} must expose a delayed raw fault with the paid floor preserved')


def manifest():
    learner = frozen.verify()
    if read_json(RECEIPT) != EXPECTED_SEAL or EXPECTED_SEAL['learner'] != learner:
        raise ValueError('complete and verify the hosted learner seal before task selection')
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the external families or frozen controller changed')
    return file_hash(LOCK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom', type=Path, required=True)
    args = parser.parse_args()
    check_protection()
    args.headroom.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.headroom, witnesses.headroom(sys.modules[__name__]))


if __name__ == '__main__':
    main()
