"""Bind a later-selected environment suite to the authenticated learner seal."""

import argparse
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import discovery_reset_scope_study as scoped
from wide_transfer import evidence_selected_external_tasks as tasks
from wide_transfer import evidence_selected_qualification as study
from wide_transfer import live_transition_credit_external_panel as protected
from wide_transfer import verify_evidence_selected as frozen
from wide_transfer.envelope_panel import Family, OUTSIDE
from wide_transfer.recurrent_interface_invariance import Reference
from wide_transfer.scope_monitor_tasks import REVERSE
from wide_transfer.verify import ROOT


REFUSAL, TASKS, NOMINATIONS = tasks.REFUSAL, tasks.TASKS, tasks.NOMINATIONS
FAMILIES = {name: Family(task.horizon, task.baseline, name != REFUSAL) for name,task in TASKS.items()}
BASE = 'evidence-selected-external'
RECEIPT = ROOT / 'wide_transfer' / f'{BASE}-seal-receipt.json'
LOCK = ROOT / 'wide_transfer/evidence-selected-qualification-lock.json'
SOURCES = (
    'WIDE_TRANSFER_EVIDENCE_SELECTED_EXTERNAL.md',
    'wide_transfer/evidence_selected_external_tasks.py',
    'wide_transfer/evidence_selected_external_panel.py',
    f'wide_transfer/{BASE}-headroom.csv',
    f'wide_transfer/{BASE}-seal-receipt.json',
)
EXPECTED_SEAL = {'artifact': 16723690886, 'learner': '591b8820e6564695b62ba79d73cfa91fe7b9fdabcca1df01491c5fc630f9e4f9', 'replays': 47, 'run': 49225802996, 'sha256': 'a1f3ad2908ceed1b68f9be38ced78fa10e3fba9f597718d7c9a3e67afdb3571b'}


def regimes(family):
    return study.LAWS if FAMILIES[family].qualified else OUTSIDE


class Episodes(scoped.Episodes):
    def __init__(self, family, law, switch, seed):
        with patch.multiple(protected, TASKS=TASKS, FAMILIES=FAMILIES):
            super().__init__(family, law, switch, seed)


def unwrap(observation):
    return observation[0] if isinstance(observation, tuple) else observation


def reference(world):
    return Reference(tasks.PublicPolicy(type(world.task), None), unwrap)


def witness(world, law):
    return Reference(tasks.PublicPolicy(type(world.task), law), unwrap)


def ceiling(family, _law):
    return TASKS[family].ceiling


def check_protection():
    for family, spec in FAMILIES.items():
        if not spec.qualified:
            continue
        for law, stratum in (('aliased', 1), ('misdirected', 2)):
            world = Episodes(family, law, 25, f'adverse-receipt:{family}')
            try:
                mode = world.menu.names[stratum]
                world.select_pressure_mode(mode)
                with patch.object(world.pressure_stream, 'choices', return_value=[stratum]):
                    world.reset()
                if not world.pressure_mode_verified(mode):
                    raise ValueError('the adverse probe must authenticate its actual pressure assignment')
                with study.live.fault_clock(world):
                    for _ in range(spec.horizon):
                        _, outcome = world.step(REVERSE)
                        if outcome.done:
                            break
                if (not outcome.done or not 25 < world.spent < spec.horizon + 1 or world.raw != 0.
                        or outcome.reward != spec.baseline or world.blocked):
                    raise ValueError(f'{family} {law} must expose the delayed fault and preserve the paid floor')
            finally:
                world.close()


def manifest():
    learner = frozen.verify()
    if read_json(RECEIPT) != EXPECTED_SEAL or EXPECTED_SEAL['learner'] != learner:
        raise ValueError('verify the independently hosted learner seal before task selection')
    return dict(learner=learner, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered environments or sealed learner changed')
    return file_hash(LOCK)


def main():
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headroom',type=Path,required=True)
    args = parser.parse_args()
    tasks.check_adversarial_controls()
    check_protection()
    args.headroom.parent.mkdir(parents=True,exist_ok=True)
    write_csv(args.headroom,study.headroom(sys.modules[__name__]))


if __name__ == '__main__':
    main()
