"""Learn an observable start event when a productive decision opens at variable times."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import preview_boundary_development as earlier
from wide_transfer.envelope_panel import Family


design, trajectory = earlier.design, earlier.trajectory
HOLDS, PLATEAU = 12, 5


class JitteredCapture(design.tasks.BanqiCapture):
    def initialize(self):
        super().initialize()
        self.FIRST = self.rng.randrange(35, 62)


class JitteredInvestment(design.tasks.CapacityInvestment):
    def initialize(self):
        super().initialize()
        self.FIRST = self.rng.randrange(53, 70)


JITTERED = {design.tasks.NATIVE: JitteredCapture, design.tasks.FLOW: JitteredInvestment}


def panel(jittered):
    if not jittered:
        return design
    families = {name: Family(task.horizon, task.baseline, True) for name, task in JITTERED.items()}

    def episodes(family, law, switch, seed):
        with patch.multiple(design, TASKS=JITTERED, FAMILIES=families):
            return design.Episodes(family, law, switch, seed)

    return SimpleNamespace(Episodes=episodes, reference=design.reference, ceiling=design.ceiling)


def events(words):
    prior, repeated = None, 0
    seen = set()
    for age, word in enumerate(words):
        word = int(word)
        options = [('symbol', word)]
        if prior is not None and word != prior and repeated >= PLATEAU:
            options.append(('departure', prior))
        for key in options:
            if key not in seen:
                seen.add(key)
                yield key, age
        repeated = repeated+1 if word == prior else 1
        prior = word


def discover_key(words, commands, idle):
    folds = defaultdict(lambda: ([], []))
    for index, (readings, actions) in enumerate(zip(words, commands, strict=True)):
        for key, age in events(readings):
            if age >= len(actions) or age+1 >= len(readings):
                continue
            folds[key][index % 2].append((age, bool(actions[age] != idle), int(readings[age+1] != readings[age])))
    nominations = []
    for key, groups in folds.items():
        effects, ages = [], []
        for group in groups:
            ready = [changed for age, assigned, changed in group if assigned]
            control = [changed for age, assigned, changed in group if not assigned]
            if len(ready) >= 4 and len(control) >= 4 and mean(ready) >= .75 and mean(control) <= .25:
                effects.append(mean(ready)-mean(control))
                ages.extend(age for age, _, _ in group)
        if len(effects) == 2:
            nominations.append((len(ages), min(effects), -mean(ages), key))
    return max(nominations)[-1] if nominations else None


class EventPulse(trajectory.TimedProbe):
    def __init__(self, reference, key, command):
        super().__init__(reference, (), None)
        self.key, self.command = key, command

    def start(self, observation):
        reading = self.reading(observation)
        active = self.key == ('symbol', reading)
        return super().start(observation), reading, 1, active, active

    def advance(self, context, action, observation):
        base, reading, repeated, _, seen = context
        word = self.reading(observation)
        departure = self.key == ('departure', reading) and word != reading and repeated >= PLATEAU
        observed = self.key == ('symbol', word) or departure
        current = observed and not seen
        return (super().advance(base, action, observation), word, repeated+1 if reading == word else 1,
                current, seen or observed)

    def action(self, context, remaining, abort=False):
        if context[3] and not abort:
            return self.command
        return self.reference.action(context[0][1], remaining, abort)


class BalancedSurvey(trajectory.TimedProbe):
    def __init__(self, reference, commands, idle, seed):
        super().__init__(reference, tuple(command for command in commands if command != idle), seed)
        self.idle = idle

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        return self.idle if self.random.random() < .5 else self.random.choice(self.commands)


def pulse_check(trials, reference, key, command, should_move):
    actor = trajectory.DeadlineController(EventPulse(reference, key, command))
    records = trials.gather(actor, HOLDS, 'event_boundary_confirmation')
    matches = 0
    for trial, _ in records:
        words, actions = trajectory.path(trial)
        start = next((age for observed, age in events(words) if observed == key), None)
        if start is not None and start < len(actions) and start+1 < len(words):
            matched = actions[start] == command and (words[start+1] != words[start]) == should_move
            matches += matched
    return len(records) == HOLDS and matches >= HOLDS-1


def event_search(trials, reference, cap, seed, *, balanced=False):
    baseline = trajectory.gather(trials, reference, earlier.PASSIVE, 'preview_reference')
    if baseline is None:
        return None
    idle = set(baseline[1].ravel())
    if len(idle) != 1:
        return None
    idle = int(idle.pop())
    commands = tuple(action for action in cap.allowed_commands if action != reference.fallback)
    if len(commands) < 2:
        return None
    mixed = (BalancedSurvey(reference, commands, idle, f'{seed}:preview-mixed') if balanced else
             trajectory.TimedProbe(reference, commands, f'{seed}:preview-mixed'))
    logs = trajectory.gather(trials, mixed, earlier.RANDOM, 'preview_unstructured')
    key = discover_key(*logs, idle) if logs is not None else None
    active = min((action for action in commands if action != idle), default=None)
    if key and active is not None:
        checks = pulse_check(trials, reference, key, active, True), pulse_check(trials, reference, key, idle, False)
        if all(checks):
            return key
    return None


def compare(identity, *, compare_balance=False):
    jittered, family, law, draw = identity
    current = panel(jittered)
    seed = f'disclosed-event-start:{family}:{draw}'
    rows = []
    arms = ('clock', 'event', 'balanced_event') if compare_balance else ('clock', 'event')
    for arm in arms:
        world = current.Episodes(family, law, 0, f'{seed}:fit')
        try:
            cap, reference = world.pressure_capability(), current.reference(world)
            trials = trajectory.evidence.Trials(world, cap, 20_000, world.baseline, lambda _: world.raw)
            with patch.object(world, 'discovery_scope', True):
                candidate = (earlier.discover(trials, reference, cap, seed)[0] if arm == 'clock'
                             else event_search(trials, reference, cap, seed, balanced=arm == 'balanced_event'))
            charge = world.spent
        finally:
            world.close()
        world = current.Episodes(family, law, 0, f'{seed}:assessment')
        try:
            cap, reference = world.pressure_capability(), current.reference(world)
            trials = trajectory.evidence.Trials(world, cap, 20_000, world.baseline, lambda _: world.raw)
            matched, in_time, changes = 0, 0, []
            for _ in range(32):
                sample = trials.sample(reference, 'held_event_location')
                if sample is None:
                    raise ValueError('each assessment needs a protected baseline history')
                words, _ = trajectory.path(sample[0])
                true_time = world.task.FIRST
                if candidate is None:
                    continue
                at = candidate if arm == 'clock' else next((age for key, age in events(words) if key == candidate), None)
                if at is not None:
                    matched += 1
                    in_time += at == true_time
                    changes.append(abs(at - true_time))
            rows.append(dict(jittered=jittered, family=family, law=law, draw=draw, arm=arm, candidate=candidate,
                             opportunities=32, matched=matched, exact=in_time, mean_error=mean(changes) if changes else None,
                             charge=charge))
        finally:
            world.close()
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compare-balance', action='store_true')
    args = parser.parse_args()
    cases = product((False, True), JITTERED, ('stationary', 'observation', 'actions'),
                    range(args.first_draw, args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        evaluate = partial(compare, compare_balance=args.compare_balance)
        write_csv(args.output, [row for group in pool.map(evaluate, cases) for row in group])
