"""Allocate protected interventions to the relationships used for composition."""

from random import Random
from unittest.mock import patch

from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_ordered_composition as composition
from wide_transfer import public_partial_roles as partial
from wide_transfer import public_role_graph as graph


class AlternatingRoles:
    """Drive one side of a checked role path while its neighbors remain idle."""

    guards, table = {}, {}

    def __init__(self, model, order, drives, idle, fallback, seed):
        self.representation, self.fallback = self, fallback
        self.first, self.last = model[:2]
        self.roles = {word: position % 2 for position, index in enumerate(order) for word in model[-1][index]}
        self.drives, self.idle = drives, idle
        self.rng = Random(seed)
        self.initial = self.rng.getrandbits(1)
        self.episode = 0

    def start(self, observation):
        active_group = (self.initial + self.episode // 2) % 2
        self.episode += 1
        return observation[0], active_group, 0

    def advance(self, context, _action, observation):
        return observation[0], context[1], context[2] + 1

    def action(self, context, _remaining, abort=False):
        if abort:
            return self.fallback
        reading, group, clock = context
        drive = self.first <= clock < self.last and self.roles.get(reading) == group
        return self.rng.choice(self.drives) if drive else self.idle


def histories(trials, actor, count, stage):
    policy = discovery.base.DeadlineController(actor)
    return tuple(discovery.words_and_commands(trial) for trial, _ in trials.gather(policy, count, stage))


def path_and_drives(model, records, commands, recover_single):
    def observed(rows, frame):
        return partial.response_counts(rows, frame, recover_single=recover_single)

    with patch.object(graph, 'responses', observed):
        edges, drives = graph.learn_links(model, records, commands)
    return graph.ordered_path(edges), drives


def sample(trials, reference, model, commands, idle, seed, *, directed, recover_single=True, uniform_seed=None):
    quota = composition.RESPONSE // 2
    uniform = discovery.base.exploration.Uniform(commands, fallback=reference.fallback,
                                                seed=uniform_seed or f'{seed}:uniform')
    first = histories(trials, uniform, quota, 'role_links')
    order, drives = path_and_drives(model, first, commands, recover_single)
    targeted = bool(directed and order and idle in commands and idle not in drives)
    actor = AlternatingRoles(model, order, drives, idle, reference.fallback, f'{seed}:targeted') if targeted else uniform
    second = histories(trials, actor, quota, 'role_signs')
    complete = len(first) == len(second) == quota
    return first + second if complete else (), dict(path=bool(order), targeted=targeted)
