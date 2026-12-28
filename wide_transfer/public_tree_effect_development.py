"""Test branching effect structure on disclosed families with fresh evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_ordered_composition as composition
from wide_transfer import public_partial_roles as partial
from wide_transfer import public_role_graph as graph
from wide_transfer import public_role_graph_external as design
from wide_transfer import public_role_interventions as interventions
from wide_transfer import public_spin_structure_engineering as engineering
from wide_transfer import public_tree_effects as tree


FANOUT = design.tasks.FANOUT
CONTROLS = engineering.other.tasks.TELEGRAPH, engineering.other.tasks.QUOTA, engineering.other.tasks.VANE


def identify(world, seed, directed, *, measure_cues=True, link_resets=composition.RESPONSE // 2):
    capability = world.pressure_capability()
    commands = tuple(command for command in capability.allowed_commands if command != world.interface.fallback)
    idle = capability.substitute
    trials = discovery.Trials(world, capability, engineering.MAX_FIT, world.baseline, lambda _: world.raw)
    sampler = discovery.base.exploration
    scout = sampler.Nonrepeating(commands, fallback=world.interface.fallback, seed=f'{seed}:source')
    source = interventions.histories(trials, scout, composition.SOURCE, 'tree_source')
    model = partial.fit(tuple(path for path, _ in source))
    if not model:
        return (), (), (), (), {}, 0
    controls = sampler.Uniform(commands, fallback=world.interface.fallback, seed=f'{seed}:uniform')
    first = interventions.histories(trials, controls, link_resets, 'tree_links')
    with patch.object(graph, 'responses', lambda rows, model: partial.response_counts(rows, model, recover_single=True)):
        links, drives = graph.learn_links(model, first, commands)
    depths = tree.depths(links)
    slots = graph.early_pairs(source, model[0], model[-1])
    if not depths or not slots or len(first) != link_resets or not measure_cues:
        return model, links, slots, drives, {}, 0
    if directed and idle in commands and idle not in drives:
        controls = tree.TreeRoles(model, depths, drives, idle, world.interface.fallback, f'{seed}:directed')
    second = interventions.histories(trials, controls, composition.RESPONSE // 2, 'tree_cues')
    counts = [partial.response_counts(first[fold::2], model, recover_single=True) for fold in (0, 1)]
    charts = graph.observation_charts(model[-1], links, *counts, drives)
    cohorts = [tree.observations(second[fold::2], model, links, charts, slots, drives, idle) for fold in (0, 1)]
    bindings = tree.bind_cues(cohorts, links, slots, drives)
    return model, links, slots, drives, bindings, sum((role, role) in charts for role in range(len(links)))


def truth(model, links, assignments, task, law):
    if not model:
        return dict(correct_links=0, correct_cues=0, incorrect_cues=0)

    def decoded(word):
        return (word - task.offset) * pow(task.scale, -1, task.modulus) % task.modulus if law == 'observation' else word

    roles = [{(decoded(word) - task.READ) // 4 for word in group} for group in model[-1]]
    if any(len(members) != 1 for members in roles) or set.union(*roles) != set(range(task.nodes)):
        return dict(correct_links=0, correct_cues=0, incorrect_cues=len(assignments))
    native = [next(iter(members)) for members in roles]
    correct = 0
    for role, predicted in enumerate(links):
        forecast = native[predicted] if predicted is not None and predicted >= 0 else predicted
        correct += forecast == task.parents[native[role]]
    cues = sum(index == native[role] and decoded(word) == task.HEADER + 2 * index
               for role, (index, word, _, _) in assignments.items())
    return dict(correct_links=correct, correct_cues=cues, incorrect_cues=len(assignments) - cues)


def compare(identity):
    family, law, draw = identity
    panel = design if family == FANOUT else engineering.other
    seed = f'disclosed-branching-role-effects:{family}:{law}:{draw}'
    rows = []
    for arm in ('uniform', 'directed'):
        world = panel.Episodes(family, law, 0, seed)
        try:
            with patch.object(world, 'discovery_scope', True):
                model, links, _, _, cues, own_charts = identify(world, seed, arm == 'directed')
            row = dict(family=family, law=law, draw=draw, arm=arm, frame=bool(model), rooted=bool(tree.depths(links)),
                       ordered=bool(graph.ordered_path(links)), own_charts=own_charts,
                       assigned_cues=len(cues), charged=world.spent)
            if family == FANOUT:
                row.update(truth(model, links, cues, design.TASKS[family], law))
            rows.append(row)
        finally:
            world.close()
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    roster = (*product((FANOUT,), engineering.ORDINARY, range(2086500, 2086512)),
              *product(CONTROLS, ('stationary', 'observation'), range(2086512, 2086516)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for cases in pool.map(compare, roster, chunksize=2) for row in cases])
