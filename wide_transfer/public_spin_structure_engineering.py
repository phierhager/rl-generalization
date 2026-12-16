"""Measure discovery, graph identification and policy admission on disclosed spin tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from random import Random
from unittest.mock import patch

from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_cue_spin_external as spin
from wide_transfer import public_cue_transfer_external_panel as other
from wide_transfer import public_frame_partition as frames
from wide_transfer import public_ordered_composition as compose
from wide_transfer import public_role_graph as graph
from wide_transfer import readout_decision_selection as admission


ORDINARY = 'stationary', 'dynamics', 'objective', 'observation', 'actions'
ADVERSE = 'aliased', 'misdirected'
MAX_FIT, PRIME = 22528, 2**31 - 1


class Relabel:
    def __init__(self, world, seed):
        self.original = world
        self.discovery_scope = world.discovery_scope
        rng = Random(seed)
        self.scale, self.offset = rng.randrange(2, PRIME), rng.randrange(PRIME)

    def __getattr__(self, name):
        return getattr(self.original, name)

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)
        if name == 'discovery_scope':
            self.original.discovery_scope = value

    def encode(self, reading):
        if type(reading) is not int or not 0 <= reading < PRIME:
            raise ValueError('the public label must be a finite integer')
        return (reading * self.scale + self.offset) % PRIME

    def reset(self):
        return self.encode(self.original.reset())

    def step(self, action):
        command, outcome = self.original.step(action)
        return command, outcome._replace(observation=self.encode(outcome.observation))

    def read_before_action(self):
        return self.encode(self.original.read_before_action())


def logs(design, family, law, seed, count, *, nonrepeating, command_seed=None):
    world = design.Episodes(family, law, 0, seed)
    try:
        capability = world.pressure_capability()
        fallback = world.interface.fallback
        commands = tuple(command for command in capability.allowed_commands if command != fallback)
        exploration = discovery.base.exploration
        factory = exploration.Nonrepeating if nonrepeating else exploration.Uniform
        logger = discovery.base.DeadlineController(factory(commands, fallback=fallback,
                                                            seed=command_seed or f'{seed}:neutral'))
        trials = discovery.Trials(world, capability, count * (world.interface.horizon + 1),
                                  world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            observed = trials.gather(logger, count, 'role_observation')
        return tuple(discovery.words_and_commands(trial) for trial, _ in observed), commands, world.spent
    finally:
        world.close()


def spin_logs(law, draw, count, nonrepeating):
    seed = f'disclosed-spin-role-effect:{law}:{draw}:{nonrepeating}'
    return logs(spin, spin.NAME, law, seed, count, nonrepeating=nonrepeating, command_seed=seed)


def native_word(reading, law):
    task = spin.TASKS[spin.NAME]
    if law == 'observation':
        return (reading - task.offset) * pow(task.scale, -1, task.modulus) % task.modulus
    return reading


def actual_sites(model, law):
    task = spin.TASKS[spin.NAME]
    return [{(native_word(word, law) - task.SITE) // 4 for word in role} for role in model[-1]]


def discover_roles(family, law, draw):
    design = spin if family == spin.NAME else other
    seed = f'disclosed-public-role-cover:{family}:{draw}'
    histories, _, charged = logs(design, family, law, seed, compose.SOURCE, nonrepeating=True)
    model = frames.fit(tuple(path for path, _ in histories))
    accuracy = None
    if model and family == spin.NAME:
        sites = actual_sites(model, law)
        accuracy = all(len(group) == 1 for group in sites) and len({next(iter(group)) for group in sites}) == len(sites)
    return dict(family=family, law=law, draw=draw, model=model, accurate=accuracy, charged=charged)


def discover_links(law, draw):
    source, _, paid = spin_logs(law, draw, compose.SOURCE, True)
    model = frames.fit(tuple(path for path, _ in source))
    if not model:
        return dict(law=law, draw=draw, model=False, correct=0, unknown=9)
    queries, commands, spent = spin_logs(law, draw, compose.RESPONSE // 2, False)
    predicted, interventions = graph.learn_links(model, queries, commands)
    sites = [next(iter(group)) for group in actual_sites(model, law)]
    correct = 0
    for index, link in enumerate(predicted):
        reference = sites[index] + 1 if sites[index] < len(sites) - 1 else None
        forecast = sites[link] if link is not None and link >= 0 else link
        correct += forecast == reference
    return dict(law=law, draw=draw, model=True, correct=correct, unknown=predicted.count(-1),
                interventions=interventions, trials=compose.SOURCE + compose.RESPONSE // 2, interactions=paid + spent)


def discover_signs(law, draw):
    source, _, paid = spin_logs(law, draw, compose.SOURCE, True)
    model = frames.fit(tuple(path for path, _ in source))
    if not model:
        return dict(law=law, draw=draw, graph=False, good=0, unknown=8)
    slots = graph.early_pairs(source, model[0], model[-1])
    histories, commands, spent = spin_logs(law, draw, compose.RESPONSE, False)
    model_data = histories[:compose.RESPONSE // 2]
    links, chosen = graph.learn_links(model, model_data, commands)
    order = graph.ordered_path(links)
    if not order or not slots:
        return dict(law=law, draw=draw, graph=False, good=0, unknown=8)
    first, second = (graph.responses(model_data[fold::2], model) for fold in (0, 1))
    charts = graph.observation_charts(model[-1], links, first, second, chosen)
    cohorts = [graph.conditional_responses(histories[compose.RESPONSE // 2 + fold::2], model, order,
                                           charts, slots, chosen, 0) for fold in (0, 1)]
    if not all(cohorts):
        return dict(law=law, draw=draw, graph=True, good=0, unknown=8)
    _, signs = graph.edge_evidence(cohorts, slots, chosen)
    accurate = sum(reading is not None and native_word(reading, law) % 2 == 0 for reading in signs)
    return dict(law=law, draw=draw, graph=True, good=accurate, unknown=signs.count(None), signs=signs, charged=paid + spent)


def controller(law, draw):
    source, _, paid = spin_logs(law, draw, compose.SOURCE, True)
    model = frames.fit(tuple(path for path, _ in source))
    options, fitted = [], dict(graph=False)
    if model:
        responses, commands, charge = spin_logs(law, draw, compose.RESPONSE, False)
        paid += charge
        options, fitted = compose.nominate(source, responses, commands, 0, f'compiled-spin-default:{draw}', model=model)
    seed = f'disclosed-spin-synthesized:{draw}'
    world = spin.Episodes(spin.NAME, law, 0, f'{seed}:screen')
    try:
        capability, reference = world.pressure_capability(), spin.reference(world)
        trials = discovery.Trials(world, capability, MAX_FIT - paid, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            selected, tested, promising = compose.select(trials, reference, options)
        spent = paid + world.spent
    finally:
        world.close()
    with patch.object(admission, 'restore', compose.restore), patch.object(admission.pressure, 'RESET_REPEATS', 16):
        result = admission.admit_and_assess(spin, spin.NAME, law, seed, selected, spent)
    return dict(law=law, draw=draw, study=fitted, tested=tested, screen_positive=promising, gain=result['offered'],
                approval=result['audit']['status'], losses=result['losses'], charged=result['charged'])


def opaque(law, draw):
    original = spin.Episodes
    native = controller(law, draw)

    def relabelled(family, regime, switch, seed):
        return Relabel(original(family, regime, switch, seed), f'disclosed-arbitrary-spin-labels:{draw}')

    with patch.object(spin, 'Episodes', relabelled):
        recoded = controller(law, draw)
    return dict(law=law, draw=draw, ordinary=native, opaque=recoded)


def roster(stage):
    role_laws = 'stationary', 'dynamics', 'observation', 'actions'
    if stage == 'roles':
        controls = other.tasks.QUOTA, other.tasks.TELEGRAPH, other.tasks.VANE
        return (*product((spin.NAME,), role_laws, range(2076000, 2076012)),
                *product(controls, role_laws, range(2076012, 2076014)))
    if stage in ('links', 'signs'):
        offset = 2076100 if stage == 'links' else 2076200
        return tuple(product(ORDINARY, range(offset, offset + 12)))
    offset = 2076300 if stage == 'controller' else 2076400
    return tuple(product((*ORDINARY, *ADVERSE), range(offset, offset + 8)))


OPERATIONS = dict(roles=discover_roles, links=discover_links, signs=discover_signs, controller=controller, opaque=opaque)


def evaluate(item):
    stage, identity = item
    return OPERATIONS[stage](*identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=OPERATIONS)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for result in workers.map(evaluate, product((args.stage,), roster(args.stage))):
            print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
