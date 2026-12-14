"""Test whether two successive position readings recover missing motion information."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import cyclic_motion_service as cycle
from wide_transfer import event_motion_development as comparison
from wide_transfer import event_motion_observer as observer
from wide_transfer import event_segmented_feedback as events
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_program_external_tasks as tasks
from wide_transfer import readout_decision_selection as admission


def fit(layout, law, seed):
    world = layout.Episodes(tasks.SLOSH, law, 0, f'{seed}:fit')
    try:
        reference, capability = layout.reference(world), world.pressure_capability()
        commands = tuple(action for action in capability.allowed_commands if action != reference.fallback)
        trials = discovery.Trials(world, capability, 18_000, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            source = cycle.sample(trials, reference, commands, seed, 24, 'pre_capture_layout')
            inferred = events.identify(source, commands, verify_cues=True)
            if inferred is None:
                return (), None, world.spent
            plan, count = inferred
            active = tuple(action for action in commands if action != plan.latch)
            logs = cycle.sample(trials, reference, active, seed, 36, 'capture_motion')
            fitted = observer.fit(plan, count, logs, commands)
            if fitted is None:
                return (), None, world.spent
            plan, parameters = fitted
            rules, _ = events.goals(trials, reference, plan, count, parameters, seed,
                                    controller=observer.Controller, tag=observer.TAG)
            return rules, parameters[1], world.spent
    finally:
        world.close()


def case(identity):
    law, jitter, draw = identity
    layout = comparison.Layout(jitter)
    seed = f'disclosed-missing-capture-state:{tasks.SLOSH}:{draw}'
    rows = []
    for history in (False, True):
        if history:
            rules, verified, spent = fit(layout, law, seed)
        else:
            _, rules, spent = comparison.learn(layout, tasks.SLOSH, law, seed, True, verify_cues=True)
            verified = None
        controller = observer.restore if history else events.restore
        with patch.object(admission, 'restore', controller), patch.object(admission.pressure, 'RESET_REPEATS', 16):
            result = admission.admit_and_assess(layout, tasks.SLOSH, law, seed, rules, spent)
        chart, ratio = verified if verified else (((), None, None), None)
        rows.append(dict(law=law, jitter=jitter, draw=draw, history=history, step=chart[1], relative_error=ratio,
                         proposed=bool(rules), gain=result['offered'], raw_losses=result['losses'], fitting=spent,
                         approval=result['audit']['status']))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    draws = range(2096640, 2096641) if args.smoke else range(2096650, 2096666)
    roster = product(('observation', 'stationary'), (False, True), draws)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for cases in pool.map(case, roster, chunksize=2) for row in cases])
