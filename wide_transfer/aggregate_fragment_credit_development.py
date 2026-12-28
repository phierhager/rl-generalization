"""Test decision gain from fragment assignment with terminal-only outcomes."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import aggregate_fragment_credit as fragments
from wide_transfer import cyclic_motion as periods
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_role_interventions as interventions
from wide_transfer import public_spin_structure_engineering as engineering
from wide_transfer import public_targeted_role_external as design
from wide_transfer import readout_decision_selection as admission


SOURCE, TRAIN, VALIDATION = 36, 120, 32
ARM_NAMES = 'pooled', 'contextual', 'validated_contextual'


def acquire(family, law, seed):
    world = design.Episodes(family, law, 0, f'{seed}:fragment-fit')
    try:
        capability, reference = world.pressure_capability(), design.reference(world)
        commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
        trials = discovery.Trials(world, capability, engineering.MAX_FIT, world.baseline, lambda _: world.raw)
        scout = discovery.base.exploration.Uniform(commands, fallback=reference.fallback, seed=f'{seed}:survey')
        with patch.object(world, 'discovery_scope', True):
            records = interventions.histories(trials, scout, SOURCE, 'fragment_timing')
            calendar = periods.calendar(records, commands, maximum_cues=fragments.MAX_CUES)
            if not calendar or trials.available() < TRAIN + VALIDATION:
                return calendar, (), (), (), world.spent
            options = fragments.programs(calendar, commands, capability.substitute)
            if len(options) < 3:
                return calendar, (), (), (), world.spent
            actor = discovery.base.DeadlineController(fragments.Controller(reference, calendar, (), True,
                                                                          assignment=options, seed=f'{seed}:assign'))
            samples = trials.gather(actor, TRAIN + VALIDATION, 'fragment_credit')
        examples = tuple(fragments.recorded(calendar, options, trial) for trial, _ in samples)
        payoffs = tuple((outcome - world.baseline) / (1. - world.baseline) for _, outcome in samples)
        if len(examples) != TRAIN + VALIDATION or not all(examples):
            return calendar, options, (), (), world.spent
        return calendar, options, examples, payoffs, world.spent
    finally:
        world.close()


def support(examples, options, policy):
    if not policy or not examples:
        return dict(complete_matches=None, minimum_fragment_count=None, fixed_policy_episode_mass=None)
    selected = dict(policy)
    training = examples[:TRAIN]
    frequencies = Counter(fragment for episode in training for fragment in episode)
    complete = sum(all(fragment == selected[cue] for cue, fragment in episode) for episode in training)
    return dict(complete_matches=complete, minimum_fragment_count=min(frequencies[item] for item in policy),
                fixed_policy_episode_mass=len(options) ** -len(training[0]))


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-aggregate-fragment-credit:{family}:{draw}'
    calendar, options, examples, outcomes, charged = acquire(family, law, seed)
    predictions = {arm: () for arm in ARM_NAMES}
    base = dict(family=family, law=law, draw=draw, calendar=bool(calendar), trained=bool(examples),
                fitting=charged, pooled_error=None, contextual_error=None, validates=False)
    if examples:
        pooled, pooled_error = fragments.fit(examples, outcomes, calendar, options, contextual=False, training=TRAIN)
        contextual, error = fragments.fit(examples, outcomes, calendar, options, contextual=True, training=TRAIN)
        validates = error <= .90 * pooled_error and error < pooled_error
        predictions.update(pooled=pooled, contextual=contextual, validated_contextual=contextual if validates else pooled)
        base.update(pooled_error=pooled_error, contextual_error=error, validates=validates)
    rows = []
    with patch.object(admission, 'restore', fragments.restore), patch.object(admission.pressure, 'RESET_REPEATS', 16):
        for arm, rules in predictions.items():
            result = admission.admit_and_assess(design, family, law, seed, rules, charged)
            policy = rules[0][0][2][1] if rules else ()
            rows.append(dict(base, arm=arm, certified=result['approved'], approval=result['audit']['status'],
                             offered=result['offered'], losses=result['losses'], charged=result['charged'],
                             program_variants=len(set(fragment for _, fragment in policy)), **support(examples, options, policy)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    families = (design.tasks.PLASTIC, design.tasks.WINDING, design.tasks.SEPARATOR)
    if args.smoke:
        roster = product(families, ('stationary', 'dynamics', 'observation'), range(2087860, 2087862))
    else:
        roster = (*product(families[:2], (*engineering.ORDINARY, *engineering.ADVERSE), range(2087868, 2087884)),
                  *product((families[2],), ('stationary', 'objective'), range(2087884, 2087892)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for cases in pool.map(case, roster, chunksize=2) for row in cases])
