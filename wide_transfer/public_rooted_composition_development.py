"""Test whether passive dynamics execute downstream decisions on a learned tree."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_ordered_composition as original
from wide_transfer import public_rooted_composition as rooted
from wide_transfer import public_spin_structure_engineering as engineering
from wide_transfer import public_tree_effect_development as evidence
from wide_transfer import readout_decision_selection as admission


ARMS = 'root_only', 'other_role', 'all_roles'
PAYOFF_ARMS = 'root_only', 'strict_root', 'strict_short_root'


def observe(panel, family, law, seed, full, link_resets):
    world = panel.Episodes(family, law, 0, f'{seed}:source')
    try:
        with patch.object(world, 'discovery_scope', True):
            fitted = evidence.identify(world, seed, directed=True, measure_cues=full, link_resets=link_resets)
        return fitted, world.spent
    finally:
        world.close()


def compare(identity):
    new_selection, family, law, draw = identity
    panel = engineering.spin if family == engineering.spin.NAME else evidence.design
    seed = f'disclosed-passive-tree-composition:{family}:{law}:{draw}'
    arms = PAYOFF_ARMS if new_selection else ARMS
    doses = {arm: (arm == 'all_roles', 32 if arm == 'strict_short_root' else 64) for arm in arms}
    evidence_sets = {(full, dose): observe(panel, family, law, seed, full, dose) for full, dose in set(doses.values())}
    records = []
    for arm in arms:
        (model, links, slots, drives, cues, _), upstream = evidence_sets[doses[arm]]
        rooted_graph = bool(rooted.depths(links))
        other = None
        if arm == 'other_role' and rooted_graph:
            other = Random(f'{seed}:wrong-root').choice([role for role, parent in enumerate(links) if parent is not None])
        world = panel.Episodes(family, law, 0, f'{seed}:queries')
        try:
            capability, reference = world.pressure_capability(), panel.reference(world)
            commands = tuple(action for action in capability.allowed_commands if action != reference.fallback)
            mode = 'all_roles' if arm == 'all_roles' else 'root_only'
            bank = rooted.bank(model, links, slots, drives, cues, commands, seed, (mode,), chosen_root=other)
            trials = discovery.Trials(world, capability, engineering.MAX_FIT - upstream, world.baseline, lambda _: world.raw)
            choose = rooted.select_high_payoff if arm in ('strict_root', 'strict_short_root') else original.select
            with patch.object(world, 'discovery_scope', True), patch.object(original, 'restore', rooted.restore):
                rules, tested, positive = choose(trials, reference, bank)
            fitting = upstream + world.spent
        finally:
            world.close()
        with patch.object(admission, 'restore', rooted.restore), patch.object(admission.pressure, 'RESET_REPEATS', 16):
            result = admission.admit_and_assess(panel, family, law, seed, rules, fitting)
        records.append(dict(family=family, law=law, draw=draw, arm=arm, rooted=rooted_graph,
                            supported_cues=len(cues), tests=tested, positive_queries=positive,
                            fit_charge=fitting, total_charge=result['charged'], offered=result['offered'],
                            approval=result['audit']['status'], assessment_losses=result['losses']))
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--high-payoff', action='store_true')
    args = parser.parse_args()
    if args.high_payoff:
        ordinary = product((True,), (evidence.FANOUT,), engineering.ORDINARY, range(2086800, 2086816))
        adverse = product((True,), (evidence.FANOUT,), engineering.ADVERSE, range(2086816, 2086824))
        boundaries = ()
    else:
        ordinary = product((False,), (evidence.FANOUT,), engineering.ORDINARY, range(2086600, 2086616))
        adverse = product((False,), (evidence.FANOUT,), engineering.ADVERSE, range(2086616, 2086624))
        boundaries = product((False,), (engineering.spin.NAME, evidence.design.tasks.LINKAGE), ('stationary', 'objective'),
                             range(2086624, 2086628))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for cases in pool.map(compare, (*ordinary, *adverse, *boundaries), chunksize=2) for row in cases])
