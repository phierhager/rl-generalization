"""Try a passive rooted controller before fitting every downstream effect."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_ordered_composition as original
from wide_transfer import public_rooted_composition as rooted
from wide_transfer import public_spin_structure_engineering as engineering
from wide_transfer import public_tree_effect_development as evidence
from wide_transfer import public_tree_effects as tree
from wide_transfer import readout_decision_selection as admission


def propose(trials, reference, capability, seed, stage):
    commands = tuple(action for action in capability.allowed_commands if action != reference.fallback)
    fitted = tree.survey(trials, reference.fallback, commands, seed)
    details = dict(rooted=bool(fitted), cues=0, root_tests=0, direct_tests=0)
    if fitted is None:
        return (), details
    if stage:
        options = rooted.bank(fitted.model, fitted.links, fitted.slots, fitted.drives, {}, commands, seed, ('root_only',))
        rules, tested, _ = rooted.select_high_payoff(trials, reference, options)
        details['root_tests'] = tested
        if rules or not trials.clean:
            return rules, details
    cues = tree.resolve(trials, fitted, reference.fallback, commands, capability.substitute, seed)
    bank = rooted.bank(fitted.model, fitted.links, fitted.slots, fitted.drives, cues, commands, seed, ('all_roles',))
    with patch.object(original, 'restore', rooted.restore):
        rules, tested, _ = original.select(trials, reference, bank)
    return rules, dict(details, cues=len(cues), direct_tests=tested)


def compare(identity):
    family, law, draw = identity
    design = engineering.spin if family == engineering.spin.NAME else evidence.design
    seed = f'disclosed-staged-rooted-composition:{family}:{law}:{draw}'
    rows = []
    for arm in ('all_roles', 'staged'):
        world = design.Episodes(family, law, 0, f'{seed}:fit')
        try:
            capability, reference = world.pressure_capability(), design.reference(world)
            trials = discovery.Trials(world, capability, engineering.MAX_FIT, world.baseline, lambda _: world.raw)
            with patch.object(world, 'discovery_scope', True):
                rules, details = propose(trials, reference, capability, seed, arm == 'staged')
            cost = world.spent
        finally:
            world.close()
        with patch.object(admission, 'restore', rooted.restore), patch.object(admission.pressure, 'RESET_REPEATS', 16):
            result = admission.admit_and_assess(design, family, law, seed, rules, cost)
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, fitting=cost, charged=result['charged'],
                         offered=result['offered'], approval=result['audit']['status'], losses=result['losses'],
                         candidate=rules[0][0][1] if rules else None, **details))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    roster = product((evidence.FANOUT,), (*engineering.ORDINARY, *engineering.ADVERSE), range(2086900, 2086916))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(compare, roster, chunksize=2) for row in batch])
