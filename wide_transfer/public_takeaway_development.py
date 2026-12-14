"""Test checked take-away dynamics on disclosed native Nim and controls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_role_interventions as interventions
from wide_transfer import public_rooted_role_external as design
from wide_transfer import public_spin_structure_engineering as engineering
from wide_transfer import public_takeaway_program as program
from wide_transfer import readout_decision_selection as admission


SOURCE = 32


def fit(family, law, draw):
    seed = f'disclosed-public-takeaway-program:{family}:{draw}'
    world = design.Episodes(family, law, 0, f'{seed}:fit')
    try:
        capability, reference = world.pressure_capability(), design.reference(world)
        commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
        scout = discovery.base.exploration.Uniform(commands, fallback=reference.fallback, seed=f'{seed}:source')
        trials = discovery.Trials(world, capability, engineering.MAX_FIT, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            histories = interventions.histories(trials, scout, SOURCE, 'takeaway_command_effects')
            fitted = program.identify(histories, commands)
            rules = program.choose(trials, reference, fitted)
        charged = world.spent
    finally:
        world.close()
    return seed, fitted, rules, charged


def case(identity):
    family, law, draw = identity
    seed, fitted, rules, charged = fit(family, law, draw)
    with patch.object(admission, 'restore', program.restore), patch.object(admission.pressure, 'RESET_REPEATS', 16):
        outcome = admission.admit_and_assess(design, family, law, seed, rules, charged)
    return dict(family=family, law=law, draw=draw, fitted=bool(fitted), proposed=bool(rules),
                approved=outcome['approved'], status=outcome['audit']['status'], offered=outcome['offered'],
                losses=outcome['losses'], fitting=charged, charged=outcome['charged'],
                misere=rules[0][0][2][2] if rules else None, modulus=fitted[0].modulus if fitted else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    native = (design.tasks.NIM,)
    if args.smoke:
        roster = product(native, ('stationary', 'objective', 'observation'), range(2089518, 2089520))
    else:
        roster = (*product(native, (*engineering.ORDINARY, *engineering.ADVERSE), range(2089520, 2089536)),
                  *product((design.tasks.MANIFOLD, design.tasks.TRAILER, design.tasks.HEDGE),
                           ('stationary', 'observation'), range(2089536, 2089540)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(case, roster, chunksize=2)))
