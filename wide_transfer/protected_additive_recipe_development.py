"""Compare checked additive count plans with the unmodified action-memory queries."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from itertools import permutations, product
from pathlib import Path
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_action_memory as incumbent
from wide_transfer import checked_additive_recipe as recipes
from wide_transfer import checked_frame_memory as frames
from wide_transfer import live_action_memory_external as design
from wide_transfer import observed_dynamics_service as pressure
from wide_transfer import protected_frame_memory_development as fit
from wide_transfer.history_return_contrast_development import feedback, unwrap
from wide_transfer.live_action_memory_external_tasks import ENGRAVE


REFERENCE, INDEPENDENT, RECIPE, PLACEBO = ARMS = (
    'protected_action_memory', 'protected_independent_action_memory',
    'protected_checked_recipe', 'protected_reassigned_recipe_counts',
)
MODE = 'additive_recipe'
NAMESPACE = 'disclosed-protected-additive-count-model'
ENGINEERING = 2300599
DRAWS = tuple(range(2300600, 2300664))
ACQUIRE = fit.acquire


class RecipeSearch:
    def __init__(self, _frame, programs, _floor):
        self.observed = {program: [] for program in programs}

    def observe(self, history, program=None):
        if program is not None:
            self.observed[program].append(history[2])

    def query(self):
        pending = next((program for program, outcomes in self.observed.items() if not outcomes), None)
        return pending if pending is not None else max(self.observed, key=lambda program: mean(self.observed[program]))

    def nominate(self, floor):
        positive = [program for program, outcomes in self.observed.items() if outcomes and max(outcomes) > floor]
        return max(positive, key=lambda program: mean(self.observed[program]), default=None)


def bank(frame, commands, reference, composed, seed):
    if not isinstance(frame, recipes.Chart):
        return incumbent.bank(frame, commands, reference, composed, seed, register=True)
    programs = [frames.Program(MODE, tuple(((index,), command) for index, command in enumerate(order)))
                for order in permutations(sorted(set(commands) - {frame.neutral}))]
    Random(f'{seed}:additive-count-query-order').shuffle(programs)
    return tuple(programs)


def search(frame, programs, floor):
    if isinstance(frame, recipes.Chart):
        return RecipeSearch(frame, programs, floor)
    return incumbent.search(frame, programs, floor)


def controller(reference, frame, program):
    if isinstance(frame, recipes.Chart):
        return recipes.RecipePolicy(frame, tuple(action for _, action in program.rule), reference.fallback)
    return incumbent.controller(reference, frame, program)


def chart_for(histories, commands, fallback, arm, seed):
    if arm in (REFERENCE, INDEPENDENT):
        return frames.infer(histories)
    transitions = []
    for words, actions, _ in histories:
        ordinary = actions[:-1] if actions and actions[-1] == fallback else actions
        transitions.append(tuple((unwrap(word), action) for word, action in zip(words[:len(ordinary)], ordinary, strict=True)))
    chart = recipes.infer(transitions, commands)
    if chart is None:
        return frames.infer(histories)
    if arm == PLACEBO:
        words, counts = zip(*chart.counts, strict=True)
        counts = list(counts)
        Random(f'{seed}:reassigned-counts').shuffle(counts)
        return replace(chart, counts=tuple(zip(words, counts, strict=True)))
    return chart


def acquire(trials, capability, seed, arm):
    reference = design.reference(trials.world)
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    adapter = SimpleNamespace(infer=partial(chart_for, commands=commands, fallback=reference.fallback, arm=arm, seed=seed),
                              bank=bank, Search=search, Controller=controller)
    with patch.object(fit, 'memory', adapter):
        if arm == REFERENCE:
            return ACQUIRE(trials, capability, seed, fit.COMPOSED)
        with patch.object(fit.live.binding.exploration, 'Repeated', feedback.Uniform):
            result = ACQUIRE(trials, capability, seed, fit.COMPOSED)
    if result[6] and result[6][0] and result[6][0][0] == MODE:
        return (*result[:7], MODE, result[8])
    return result


def roster(draw, count=1):
    for family in design.FAMILIES:
        yield from product((family,), design.regimes(family), range(draw, draw + count))


def challenge(law, draw):
    seed = f'{NAMESPACE}:pressure:{draw}'
    world = design.Episodes(ENGRAVE, law, 0, seed)
    try:
        capability = world.pressure_capability()
        trials = (len(capability.catalogue.names) - 1) * pressure.REPAIR_CHALLENGES
        deadline = trials * (world.interface.horizon + 1)
        details = dict(start=0, fit_charge=0, source=())
        cause = pressure.repair_challenge(world, design.reference(world), capability, deadline, seed,
                                           world.baseline, lambda _: world.raw, details)
        return dict(pressure_result=cause or 'clear', pressure_resets=len(details['source']),
                    pressure_charge=details['fit_charge'], pressure_receipt_sha256=fit.original.encoding(details['source']))
    finally:
        world.close()


def compare(identity):
    with patch.multiple(fit, design=design, NAMESPACE=NAMESPACE, ARMS=ARMS, acquire=acquire):
        rows = fit.compare(identity)
    family, law, draw = identity
    if family == ENGRAVE:
        evidence = challenge(law, draw)
        return [dict(row, **evidence) for row in rows]
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--draw', type=int, default=ENGINEERING)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    options = cli.parse_args()
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        write_csv(options.output, [row for batch in pool.map(compare, roster(options.draw)) for row in batch])
