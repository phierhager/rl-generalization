"""Compare settled and transient capture policies on disclosed motion processes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import event_motion_development as disclosed
from wide_transfer import event_segmented_feedback as events
from wide_transfer import motion_target_geometry as geometry
from wide_transfer import observed_dynamics_external as flow
from wide_transfer import reachable_capture as reachable


ROTATING = flow.tasks.VORTEX
FAMILIES = (ROTATING, disclosed.first.TRAILER, disclosed.second.SLOSH)


def fixture(family):
    if family == ROTATING:
        return SimpleNamespace(Episodes=flow.Episodes, reference=flow.reference, ceiling=flow.ceiling,
                               families=flow.FAMILIES)
    return disclosed.Layout(True)


def learn(layout, family, law, seed, arm):
    process = layout.Episodes(family, law, 0, f'{seed}:fit')
    try:
        reference, cap = layout.reference(process), process.pressure_capability()
        commands = tuple(action for action in cap.allowed_commands if action != reference.fallback)
        trials = disclosed.discovery.Trials(process, cap, 24_000, process.baseline, lambda _: process.raw)
        with patch.object(process, 'discovery_scope', True):
            source = disclosed.cycle.sample(trials, reference, commands, seed, 24, 'capture_scout')
            detected = events.identify(source, commands, verify_cues=True)
            if not detected:
                return False, False, (), None, process.spent
            plan, count = detected
            active = tuple(action for action in commands if action != plan.latch)
            logs = disclosed.cycle.sample(trials, reference, active, seed, 36, 'capture_motion')
            plan, parameters = events.fit(plan, count, logs, commands)
            if parameters is None:
                return True, False, (), None, process.spent
            methods = dict(transient=reachable.fit, portfolio=reachable.portfolio,
                           settled=partial(events.goals, controller=geometry.Controller, tag=geometry.TAG))
            fit = methods[arm]
            rules, error = fit(trials, reference, plan, count, parameters, seed)
            return True, True, rules, error, process.spent
    finally:
        process.close()


def case(identity, *, portfolio=False):
    family, law, draw = identity
    layout = fixture(family)
    seed = f'disclosed-reachable-capture:{family}:{draw}'
    output = []
    for arm in ('settled', 'portfolio' if portfolio else 'transient'):
        frame, chart, rules, error, charge = learn(layout, family, law, seed, arm)
        route = rules[0][0][0] if rules else None
        restore = reachable.restore if route == reachable.TAG else geometry.restore
        with (patch.object(disclosed.admission, 'restore', restore),
              patch.object(disclosed.admission.pressure, 'RESET_REPEATS', 16)):
            scored = disclosed.admission.admit_and_assess(layout, family, law, seed, rules, charge)
        output.append(dict(family=family, law=law, draw=draw, arm=arm, frame=frame, chart=chart,
                           proposed=bool(rules), error=error, fit=charge, status=scored['audit']['status'],
                           gain=scored['offered'], raw_losses=scored['losses'], route=route))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--portfolio', action='store_true')
    args = parser.parse_args()
    laws = ('stationary',) if args.smoke else ('stationary', 'dynamics', 'objective', 'actions', 'observation')
    start = 2100720 if args.portfolio else 2100700
    draws = (start - 1,) if args.smoke else range(start, start + 16)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        evaluate = partial(case, portfolio=args.portfolio)
        write_csv(args.output, [row for batch in pool.map(evaluate, product(FAMILIES, laws, draws), chunksize=1)
                               for row in batch])
