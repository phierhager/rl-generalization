"""Test candidate graph codebooks against terminal outcomes in disclosed tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_graph_program as programs
from wide_transfer import public_role_interventions as interventions
from wide_transfer import public_spin_structure_engineering as engineering
from wide_transfer import public_targeted_role_external as design
from wide_transfer import readout_decision_selection as admission


SOURCE = 32


def search(trials, reference, commands, idle, seed, paths):
    bank, details = programs.candidates(paths, tuple(command for command in commands if command != idle), seed)
    rules, checked = programs.choose(trials, reference, bank)
    return rules, dict(details, checked=checked)


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-public-graph-program:{family}:{draw}'
    world = design.Episodes(family, law, 0, f'{seed}:fit')
    try:
        capability, reference = world.pressure_capability(), design.reference(world)
        commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
        scout = discovery.base.exploration.Uniform(commands, fallback=reference.fallback, seed=f'{seed}:source')
        trials = discovery.Trials(world, capability, engineering.MAX_FIT, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            histories = interventions.histories(trials, scout, SOURCE, 'weighted_graph_frame')
            rules, diagnostics = search(trials, reference, commands, capability.substitute, seed,
                                        tuple(words for words, _ in histories))
        charged = world.spent
    finally:
        world.close()
    with patch.object(admission, 'restore', programs.restore), patch.object(admission.pressure, 'RESET_REPEATS', 16):
        outcome = admission.admit_and_assess(design, family, law, seed, rules, charged)
    goal = rules[0][0][2][2:4] if rules else ()
    return dict(family=family, law=law, draw=draw, status=outcome['audit']['status'], offered=outcome['offered'],
                losses=outcome['losses'], fitting=charged, charged=outcome['charged'], chosen_goal='-'.join(map(str, goal)),
                **diagnostics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    task = (design.tasks.SEPARATOR,)
    laws = (*engineering.ORDINARY, *engineering.ADVERSE)
    if args.smoke:
        roster = product(task, laws, range(2087950, 2087952))
    else:
        roster = (*product(task, laws, range(2087960, 2087976)),
                  *product((design.tasks.FLUORESCENCE, design.tasks.PLASTIC, design.tasks.WINDING),
                           ('stationary', 'observation'), range(2087976, 2087980)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(case, roster, chunksize=2)))
