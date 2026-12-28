"""Test independent context fields and their interactions under sparse terminal feedback."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_role_interventions as history
from wide_transfer import public_rooted_role_external as design
from wide_transfer import public_spin_structure_engineering as engineering
from wide_transfer import readout_decision_selection as admission
from wide_transfer import terminal_context_program as method


SOURCE = 16
ARMS = 'constant', 'marginal', 'interaction'


def fit(family, law, seed, mode):
    world = design.Episodes(family, law, 0, f'{seed}:fit')
    try:
        capability, reference = world.pressure_capability(), design.reference(world)
        commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
        trials = discovery.Trials(world, capability, engineering.MAX_FIT, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            records = history.histories(trials, reference, SOURCE, 'terminal_context_clock')
            frame = method.identify(records)
            options = method.bank(frame, commands, capability.substitute, mode) if frame else ()
            rules, tests = method.select(trials, reference, options)
        return frame, rules, tests, world.spent
    finally:
        world.close()


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-terminal-context:{family}:{draw}'
    rows = []
    for mode in ARMS:
        frame, rules, tests, spent = fit(family, law, seed, mode)
        with patch.object(admission, 'restore', method.restore), patch.object(admission.pressure, 'RESET_REPEATS', 16):
            result = admission.admit_and_assess(design, family, law, seed, rules, spent)
        rows.append(dict(family=family, law=law, draw=draw, model=mode, fields=len(frame.fields) if frame else None,
                         period=frame.period if frame else None, commitment=frame.commit if frame else None,
                         tests=tests, fitting=spent, proposed=bool(rules), approvals=result['approved'],
                         offered=result['offered'], raw_losses=result['losses'], status=result['audit']['status']))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    laws = (*engineering.ORDINARY, *engineering.ADVERSE)
    if args.smoke:
        roster = product((design.tasks.HEDGE,), laws, range(2089920, 2089921))
    else:
        roster = (*product((design.tasks.HEDGE,), laws, range(2089930, 2089946)),
                  *product((design.tasks.NIM, design.tasks.TRAILER, design.tasks.MANIFOLD),
                           ('stationary', 'observation'), range(2089946, 2089950)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for cases in pool.map(case, roster, chunksize=2) for row in cases])
