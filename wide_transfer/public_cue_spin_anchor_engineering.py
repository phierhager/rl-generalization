"""Measure evidence loss when a transient goal field disappears from memory."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from statistics import mean
from unittest.mock import patch

from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_cue_spin_external as design
from wide_transfer.scope_monitor_tasks import FAST


PAIR_DRAWS = range(2057600, 2057856)
NEUTRAL_DRAWS = range(2067000, 2075192)


class VerifyAtEnd:
    def __init__(self, actor):
        self.actor, self.representation = actor, actor.representation
        self.fallback, self.guards, self.table = actor.fallback, actor.guards, actor.table

    def action(self, state, remaining, abort=False):
        return FAST if remaining == 2 and not abort else self.actor.action(state, remaining, abort)


def assay(world, actor, *, include_reset=False):
    capability = world.pressure_capability()
    policy = discovery.base.DeadlineController(actor)
    trials = discovery.Trials(world, capability, world.interface.horizon + 1, world.baseline, lambda _: world.raw)
    with patch.object(world, 'discovery_scope', True):
        sample = trials.sample(policy, 'spin_anchor_engineering')
    if sample is None or len(sample[0].trace) != world.interface.horizon - 1 or world.blocked:
        raise ValueError('the engineering comparison requires a complete authenticated protected reset')
    history, payout = sample
    path = tuple((command, outcome.observation) for _, command, outcome in history.trace)
    if include_reset:
        path = history.observation, path
    return path, (payout - world.baseline) / (world.task.ceiling - world.baseline)


def anchored(draw, sign, masked):
    world = design.Episodes(design.NAME, 'stationary', 0, f'disclosed-spin-anchor:{draw}')
    try:
        actor = design.witness(world, 'stationary')
        initialize, start = world.task.initialize, actor.start

        def matched_initialization():
            initialize()
            world.task.anchor = sign

        def initial_view(reading):
            if masked:
                reading = world.task.BOND
            return start(reading)

        with patch.object(world.task, 'initialize', matched_initialization), patch.object(actor, 'start', initial_view):
            return assay(world, actor)
    finally:
        world.close()


def masked_pair(draw):
    paired = {mask: [anchored(draw, sign, mask) for sign in (-1, 1)] for mask in (False, True)}
    missing = paired[True]
    if missing[0][0] != missing[1][0] or sum(gain > 0. for _, gain in missing) > 1:
        raise ValueError('masking the anchor should preserve the post-reset history under either anchor')
    return tuple(tuple(gain for _, gain in paired[mask]) for mask in (False, True))


def blind_attempt(identity):
    law, draw = identity
    seed = f'disclosed-spin-neutral:{draw}'
    results = []
    for verify in (False, True):
        world = design.Episodes(design.NAME, law, 0, f'{seed}:world')
        try:
            cap = world.pressure_capability()
            commands = tuple(command for command in cap.allowed_commands if command != world.interface.fallback)
            policy = discovery.base.exploration.Nonrepeating(commands, fallback=world.interface.fallback,
                                                             seed=f'{seed}:commands')
            results.append(assay(world, VerifyAtEnd(policy) if verify else policy))
        finally:
            world.close()
    if results[0][0][:-1] != results[1][0][:-1]:
        raise ValueError('only the terminal decision may differ in the blind pair')
    return tuple(gain for _, gain in results)


def main():
    with ProcessPoolExecutor(max_workers=6) as workers:
        masks = list(workers.map(masked_pair, PAIR_DRAWS, chunksize=8))
        print('anchor view', len(masks), [mean(gain for row in masks for gain in row[index]) for index in range(2)],
              [sum(gain > 0. for row in masks for gain in row[index]) for index in range(2)], flush=True)
        for law in ('stationary', 'objective'):
            matched = list(workers.map(blind_attempt, product((law,), NEUTRAL_DRAWS), chunksize=32))
            print(law, len(matched), [sum(pair[index] > 0. for pair in matched) for index in range(2)],
                  [mean(pair[index] for pair in matched) for index in range(2)], flush=True)


if __name__ == '__main__':
    main()
