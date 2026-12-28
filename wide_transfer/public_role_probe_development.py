"""Compare protected role-targeted assignments with uniform intervention."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_ordered_composition as compose
from wide_transfer import public_partial_roles as partial
from wide_transfer import public_partial_roles_development as rare
from wide_transfer import public_role_interventions as interventions
from wide_transfer import public_spin_structure_engineering as engineering
from wide_transfer import readout_decision_selection as admission


def nominate(trials, reference, capability, seed, targeted, recover_single=False):
    sampler = discovery.base.exploration
    commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
    idle = capability.substitute
    actor = sampler.Nonrepeating(commands, fallback=reference.fallback, seed=f'{seed}:source')
    source = interventions.histories(trials, actor, compose.SOURCE, 'role_source')
    model = partial.fit(tuple(path for path, _ in source))
    if not model:
        return (), dict(path=False, targeted=False, graph=False, supported=0, queries=0)
    responses, probes = interventions.sample(trials, reference, model, commands, idle, seed,
                                             directed=targeted, recover_single=recover_single)
    if not responses:
        return (), dict(probes, graph=False, supported=0, queries=0)
    bank, evidence = partial.nominate(source, responses, commands, idle, seed, model=model,
                                      recover_single=recover_single)
    rules, queries, _ = compose.select(trials, reference, bank)
    return rules, dict(probes, graph=evidence['graph'], supported=evidence.get('supported', 0), queries=queries)


def compare(identity):
    single_gap, condition, law, draw = identity
    design = engineering.spin
    family = design.NAME
    seed = f'disclosed-role-targeted-assignments:{condition}:{law}:{draw}'
    standard = design.Episodes

    def build(task, regime, switch, key):
        native = standard(task, regime, switch, key)
        return rare.RareReadings(native, f'{key}:rare-words') if condition == 'rare' else native

    rows = []
    arms = ('directed', 'single_gap') if single_gap else ('uniform', 'directed')
    for arm in arms:
        world = build(family, law, 0, f'{seed}:search')
        try:
            capability, reference = world.pressure_capability(), design.reference(world)
            trials = discovery.Trials(world, capability, engineering.MAX_FIT, world.baseline, lambda _: world.raw)
            with patch.object(world, 'discovery_scope', True):
                rules, evidence = nominate(trials, reference, capability, seed, arm != 'uniform',
                                           recover_single=arm == 'single_gap')
            fitting = world.spent
        finally:
            world.close()
        with (patch.object(design, 'Episodes', build), patch.object(admission, 'restore', compose.restore),
              patch.object(admission.pressure, 'RESET_REPEATS', 16)):
            result = admission.admit_and_assess(design, family, law, seed, rules, fitting)
        rows.append(dict(condition=condition, law=law, draw=draw, arm=arm, fitting=fitting,
                         charged=result['charged'], approval=result['audit']['status'],
                         gain=result['offered'], raw_losses=result['losses'], **evidence))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--single-gap', action='store_true')
    args = parser.parse_args()
    conditions = ('rare',) if args.single_gap else ('native', 'rare')
    draws = range(2078500, 2078516) if args.single_gap else range(2078400, 2078408)
    roster = product((args.single_gap,), conditions, (*engineering.ORDINARY, *engineering.ADVERSE), draws)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for result in pool.map(compare, roster, chunksize=2) for row in result])


if __name__ == '__main__':
    main()
