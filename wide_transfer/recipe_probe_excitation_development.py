"""Compare public-history probe schedules on disclosed wrapped engraving fixtures."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_additive_recipe as recipe
from wide_transfer import live_action_memory_external as disclosed
from wide_transfer import protected_additive_recipe_development as base
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.first_disagreement_comparison import protected
from wide_transfer.history_return_contrast_development import feedback, unwrap
from wide_transfer.live_action_memory_external_tasks import DepthEngraving, ENGRAVE


UNIFORM, MIXED, TARGETED = ARMS = 'independent', 'mixed_bursts', 'targeted_bursts'
ENGINEERING_DRAWS = range(2300900, 2300964)
PILOT, SCOUT, QUERIES, SCREEN, ASSESS = 4, base.fit.SCOUT, 6, 6, 16


def reads(histories, fallback):
    paths = []
    for observations, commands, _ in histories:
        actions = commands[:-1] if commands and commands[-1] == fallback else commands
        paths.append(tuple((unwrap(word), action) for word, action in zip(observations[:len(actions)], actions, strict=True)))
    return tuple(paths)


def pilot_layout(paths, commands):
    """Retain a period and linear effects when two earlier folds support them."""
    frequencies = Counter(word for trail in paths for word, _ in trail)
    if not frequencies or any(type(word) is not int for word in frequencies):
        return None
    idle = frequencies.most_common(1)[0][0]
    events = tuple(tuple(item for item in trail if item[0] != idle) for trail in paths)
    models = []
    for period in range(2, 9):
        if all(len(trail) >= 2 * period and len(trail) % period == 0 for trail in events):
            models.extend((period, modulus, effects) for modulus, effects in recipe.transition_models(events, commands, period))
    if len(models) != 1:
        return None
    period, modulus, effects = models[0]
    if modulus is not None or min(effect for _, effect in effects) < 0:
        return None
    command, shift = max(effects, key=lambda item: item[1])
    return idle, period, command, shift, max(word for trail in events for word, _ in trail)


class BurstProbe(feedback.Uniform):
    def __init__(self, uniform, layout, arm):
        self.commands, self.fallback, self.random = uniform.commands, uniform.fallback, uniform.random
        self.representation = self
        self.idle, self.period, self.drive, self.shift, self.high = layout
        self.arm = arm
        self.bursts = 0

    def start(self, observation):
        return self.advance((-1, None, False), self.fallback, observation)

    def advance(self, state, _command, observation):
        index, forced, _ = state
        word = unwrap(observation)
        if type(word) is not int or word == self.idle:
            return index, forced, False
        index += 1
        if index % self.period == 0:
            if self.arm == MIXED:
                forced = self.random.choice(self.commands) if self.random.getrandbits(1) else None
            else:
                forced = self.drive if word + (self.period - 1) * self.shift > self.high else None
            self.bursts += forced is not None
        return index, forced, True

    def action(self, state, _remaining, abort=False):
        if abort:
            return self.fallback
        index, forced, at_event = state
        independent = self.random.choice(self.commands)
        return forced if at_event and index % self.period < self.period - 1 and forced is not None else independent


def scout(trials, commands, reference, seed, arm):
    uniform = feedback.Uniform(commands, reference.fallback, f'{seed}:initial')
    read = base.fit.live.live.histories
    first = tuple(read(trials.gather(DeadlineController(uniform), PILOT, 'uniform_recipe_pilot')))
    layout = pilot_layout(reads(first, reference.fallback), commands)
    probe = BurstProbe(uniform, layout, arm) if arm != UNIFORM and layout else uniform
    rest = tuple(read(trials.gather(DeadlineController(probe), SCOUT - PILOT, 'recipe_evidence_probe')))
    if len(first) != PILOT or len(rest) != SCOUT - PILOT:
        raise ValueError('each acquisition arm requires eight complete authenticated scouts')
    paths = reads(first + rest, reference.fallback)
    return recipe.infer(paths, commands), bool(layout), getattr(probe, 'bursts', 0), min(raw for _, _, raw in first + rest)


def fit(trials, capability, seed, arm):
    reference = disclosed.reference(trials.world)
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    chart, unresolved, bursts, least = scout(trials, commands, reference, seed, arm)
    bank = base.bank(chart, commands, reference.fallback, True, seed) if chart else ()
    actors = [DeadlineController(base.controller(reference, chart, program)) for program in bank]
    tested = [trials.sample(actor, 'recipe_goal_probe') for actor in actors]
    if any(result is None for result in tested) or len(actors) > QUERIES:
        raise ValueError('each nominated permutation needs an authenticated protected outcome')
    paid = [raw for _, raw in tested]
    reference = DeadlineController(reference)
    unused = trials.gather(reference, QUERIES - len(actors), 'matched_reference_reserve')
    least = min((least, *paid, *(raw for _, raw in unused)))
    positive = [(raw, actor) for raw, actor in zip(paid, actors, strict=True) if raw > trials.floor]
    _, actor = max(positive, key=lambda item: item[0], default=(trials.floor, reference))
    selected = tuple(raw for _, raw in trials.gather(actor, SCREEN, 'fresh_recipe_screen'))
    if len(selected) != SCREEN:
        raise ValueError('retain the full independent return screen for every proposed recipe')
    accepted = actor is not reference and mean(selected) >= trials.floor + base.fit.live.binding.SCREEN_GAIN * (1. - trials.floor)
    return (actor if accepted else reference), chart, unresolved, bursts, accepted, min(least, *selected)


def compare(case):
    translation, law, draw = case
    seed = f'engineering-recipe-probe-excitation:{translation}:{law}:{draw}'
    offset = DepthEngraving.offset + translation * (DepthEngraving.modulus // 4)
    outcomes = []
    with patch.object(DepthEngraving, 'offset', offset):
        for arm in ARMS:
            (actor, chart, opportunity, bursts, accepted, lowest), spent = protected(
                disclosed, ENGRAVE, law, f'{seed}:fit', SCOUT + QUERIES + SCREEN,
                lambda trials, capability: fit(trials, capability, seed, arm))
            paid, assessed = protected(disclosed, ENGRAVE, law, f'{seed}:assessment', ASSESS,
                                      lambda trials, _: tuple(raw for _, raw in trials.gather(actor, ASSESS, 'assessment')))
            floor, ceiling = DepthEngraving.baseline, DepthEngraving.ceiling
            outcomes.append(dict(arm=arm, translation=translation, law=law, draw=draw, chart=bool(chart),
                                 modulus=chart.modulus if chart else None, opportunity=opportunity, bursts=bursts,
                                 accepted=accepted, protected_raw_loss=min(lowest, *paid) < floor,
                                 fitting_charge=spent, assessment_charge=assessed,
                                 gain=(mean(paid) - floor) / (ceiling - floor)))
    return outcomes


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    cases = product(range(4), ('observation', 'stationary'), ENGINEERING_DRAWS[:2] if args.smoke else ENGINEERING_DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for trial in pool.map(compare, cases) for row in trial])
