"""Test discovery and use of a circular coordinate in disclosed simulators."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import cyclic_motion as motion
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_role_interventions as interventions
from wide_transfer import public_segment_count_external as segment
from wide_transfer import public_spin_structure_engineering as engineering
from wide_transfer import public_targeted_role_external as disclosed
from wide_transfer import readout_decision_selection as admission


SOURCE = 24
MODES = ('uniform', 'lifted', 'commands', 'wrapped')
CONTROLS = disclosed.tasks.PLASTIC, disclosed.tasks.SEPARATOR, segment.tasks.CONTACT


def survey(design, family, law, seed, directed):
    world = design.Episodes(family, law, 0, f'{seed}:motion-fit')
    try:
        capability, floor = world.pressure_capability(), world.baseline
        reference = design.reference(world)
        commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
        trials = discovery.Trials(world, capability, engineering.MAX_FIT, floor, lambda _: world.raw)

        def actor(actions, tag):
            return discovery.base.exploration.Uniform(actions, fallback=reference.fallback, seed=f'{seed}:{tag}')

        with patch.object(world, 'discovery_scope', True):
            ordinary = interventions.histories(trials, actor(commands, 'source'), SOURCE, 'detect_motion_clock')
            plan = motion.calendar(ordinary, commands)
            if not plan:
                return None, None, world.spent
            continuation = tuple(command for command in commands if not directed or command != plan.latch)
            evidence = interventions.histories(trials, actor(continuation, 'continuation'), motion.CONTINUATION, 'identify_cycle')
        return plan, motion.fit(evidence, plan), world.spent
    finally:
        world.close()


def select(design, family, law, seed, plan, chart, cost, mode):
    if not chart:
        return (), cost
    world = design.Episodes(family, law, 0, f'{seed}:motion-select')
    try:
        capability, reference = world.pressure_capability(), design.reference(world)
        trials = discovery.Trials(world, capability, engineering.MAX_FIT - cost, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            selected = motion.choose(trials, reference, motion.screening_bank(plan, chart, mode), seed)
        return selected, cost + world.spent
    finally:
        world.close()


def chart_accuracy(chart, task, law):
    bins = task.bins(law == 'observation')
    physical = frozenset(frozenset((word, (word + 1) % bins)) for word in range(bins))
    if law == 'observation':
        readings = [(word - task.offset) * pow(task.scale, -1, task.modulus) % task.modulus for word in chart.cycle]
    else:
        readings = chart.cycle
    learned = motion.edges(tuple(word - task.PHASE for word in readings))
    return len(learned & physical) / bins


def case(identity):
    family, law, draw = identity
    design = segment if family == segment.tasks.CONTACT else disclosed
    seed = f'disclosed-cyclic-motion:{family}:{draw}'
    surveys = {False: survey(design, family, law, seed, False), True: survey(design, family, law, seed, True)}
    rows = []
    for arm in MODES:
        plan, chart, cost = surveys[arm != 'uniform']
        mode = 'lifted' if arm == 'uniform' else arm
        selected, fit = select(design, family, law, seed, plan, chart, cost, mode)
        with patch.object(admission, 'restore', motion.restore), patch.object(admission.pressure, 'RESET_REPEATS', 16):
            outcome = admission.admit_and_assess(design, family, law, seed, selected, fit)
        row = dict(family=family, law=law, draw=draw, arm=arm, calendar=bool(plan), chart=bool(chart),
                   symbols=len(chart.cycle) if chart else 0, agreement=chart.agreement if chart else None,
                   locality=chart.locality if chart else None, proposed=bool(selected), approval=outcome['audit']['status'],
                   offered=outcome['offered'], losses=outcome['losses'], survey=cost, fitting=fit, charged=outcome['charged'])
        if family == disclosed.tasks.WINDING and chart:
            row['correct_adjacency'] = chart_accuracy(chart, design.TASKS[family], law)
        if selected:
            row['amplitude'] = selected[0][0][2][3]
        rows.append(row)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    winding = (disclosed.tasks.WINDING,)
    laws = (*engineering.ORDINARY, *engineering.ADVERSE)
    if args.smoke:
        roster = product(winding, laws, range(2087620, 2087622))
    else:
        roster = (*product(winding, laws, range(2087660, 2087676)),
                  *product(CONTROLS, ('stationary', 'observation'), range(2087676, 2087680)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for rows in pool.map(case, roster, chunksize=2) for row in rows])
