"""A disclosed check of one-step challenges on the frozen numerical controller."""

from concurrent.futures import ProcessPoolExecutor
import json
from random import Random
from unittest.mock import patch

from wide_transfer import evidence_selected_control as core
from wide_transfer import public_cue_transfer as method
from wide_transfer import public_cue_transfer_evaluation as evaluator
from wide_transfer import public_cue_transfer_external_panel as panel
from wide_transfer.public_cue_continuous_context_engineering import quadratic


FAMILY = panel.tasks.VANE
LAWS = 'stationary', 'dynamics', 'aliased', 'misdirected'
DRAWS = range(2056600, 2056612)


def nominate(seed):
    world = panel.Episodes(FAMILY, 'stationary', 0, f'{seed}:fit')
    try:
        reference, capabilities = panel.reference(world), world.pressure_capability()
        with patch.object(core.motion, 'quadratic', quadratic):
            options, status, proof = core.Learner(True, use_censored=True).fit(
                world, reference, capabilities, 22528, seed, world.baseline, lambda _: world.raw)
        if status != 'complete' or not options:
            return (), proof['route']
        return options[0][2], proof['route']
    finally:
        world.close()


def test(seed, law, rules, extend):
    world = panel.Episodes(FAMILY, law, 0, f'{seed}:pressure')
    try:
        cap, reference = world.pressure_capability(), panel.reference(world)
        options = set(cap.allowed_commands) - {cap.substitute, reference.fallback}
        policy = core.restore(reference, world.interface.horizon, rules, evidence=True)
        actor = method.RepeatOnce(policy, options) if extend else policy
        schedule = method.pressure_schedule(cap, f'{seed}:schedule')
        trials = core.Trials(world, cap, len(schedule) * (world.interface.horizon + 1),
                            world.baseline, lambda _: world.raw)
        checks = []
        with patch.object(core.motion, 'quadratic', quadratic), evaluator.live.fault_clock(world):
            for mode in schedule:
                result = method.sequence_probe(trials, actor, mode, options)
                if not result[-1] or world.blocked:
                    raise ValueError('checks need an authenticated mode and paid floor on every reset')
                checks.append(result)
        return checks
    finally:
        world.close()


def case(draw):
    seed = f'disclosed-generic-sequence-challenge:{draw}'
    rules, route = nominate(seed)
    if not rules:
        return dict(draw=draw, route=route, checks={})
    cells = {law: {label: test(seed, law, rules, extend)
                   for label, extend in (('exact', False), ('extend', True))} for law in LAWS}
    return dict(draw=draw, route=route, checks=cells)


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=4) as workers:
        for row in workers.map(case, DRAWS):
            print(json.dumps(row, sort_keys=True), flush=True)
