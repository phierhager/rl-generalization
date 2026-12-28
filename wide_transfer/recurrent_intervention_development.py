"""Test learning recurrent commands from randomized complete protected episodes."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import repeat_assurance_panel as tasks
from wide_transfer.context_balanced_probes import protected_trial
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.long_lease_retention_development import check
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials


DISCOVERY = 48
FEATURES = 12
DEPTH = 3
BLOCKS = 24
OUTPUT_RULES = 4
HARM_LEASE = 100
GAIN_RESERVE = 32
ASSESS = 128
ARMS = {'three_changes': 3, 'recurrent': None}
COMMANDS = (KEEP, SECURE, REVERSE)


def features(reading, history):
    return ((0, reading, 0), *((lag, reading, former)
                               for lag, former in enumerate(reversed(history), 1) if former != reading))


@dataclass(frozen=True)
class History:
    reading: int
    past: tuple[int, ...] = ()
    changed: int = 0


class Feedback:
    """Apply fitted rules whenever their observed conditions recur."""

    guards, table = {}, {}

    def __init__(self, fallback, rules=(), cap=None, visible=False):
        self.representation, self.fallback = self, fallback
        self.rules, self.cap, self.visible = rules, cap, visible

    def reading(self, observation):
        return observation[0] if self.visible else observation

    def start(self, observation):
        return History(self.reading(observation))

    def advance(self, state, command, observation):
        return History(self.reading(observation), (*state.past, state.reading)[-DEPTH:],
                       state.changed + (command in COMMANDS[1:]))

    def action(self, state, _remaining, abort=False):
        if abort:
            return self.fallback
        if self.cap is not None and state.changed >= self.cap:
            return KEEP
        matching = features(state.reading, state.past)
        return next((command for key, command in self.rules if key in matching), KEEP)


def trial(checked, raw, rules=(), cap=None, *, visible=False):
    controller = DeadlineController(Feedback(checked.interface.fallback, rules, cap, visible))
    path = protected_trial(checked, controller, raw.baseline, checked.spent + checked.interface.horizon + 1)
    return raw.raw, path


def discover(checked, world):
    episode_presence, repetitions = Counter(), Counter()
    for _ in range(DISCOVERY):
        _, path = trial(checked, world)
        reading, past, counts = path.observation, (), Counter()
        for remaining, _, outcome in path.trace:
            if remaining > 1:
                counts.update(features(reading, past))
            past, reading = (*past, reading)[-DEPTH:], outcome.observation
        episode_presence.update(counts.keys())
        repetitions.update(key for key, count in counts.items() if count >= 2)
    supported = sorted((key for key, count in repetitions.items() if count >= DISCOVERY // 4),
                       key=lambda key: (-repetitions[key], -episode_presence[key], key))
    return supported[:FEATURES]


def learn(family, law, seed):
    world = tasks.Episodes(family, law, 0, f'recurrent-fit:{seed}')
    try:
        checked = CheckedTrials(world)
        keys = discover(checked, world)
        order = Random(f'recurrent-balanced:{seed}')
        evidence = defaultdict(list)
        for block in range(BLOCKS):
            work = list(product(keys, COMMANDS))
            order.shuffle(work)
            for key, command in work:
                raw, path = trial(checked, world, ((key, command),))
                applied = sum(action == command for _, action, _ in path.trace) if command != KEEP else 0
                evidence[key, command, block % 2].append((raw, applied))
        ranked = []
        for key in keys:
            for command in COMMANDS[1:]:
                samples = [evidence[key, command, fold] for fold in (0, 1)]
                if any(sum(count > 0 for _, count in batch) < BLOCKS // 4 or
                       min(raw for raw, _ in batch) < world.baseline for batch in samples):
                    continue
                gains = [mean(raw for raw, _ in batch) - mean(raw for raw, _ in evidence[key, KEEP, fold])
                         for fold, batch in enumerate(samples)]
                if min(gains) > .008:
                    ranked.append((min(gains), key, command))
        chosen = []
        for _, key, command in sorted(ranked, reverse=True):
            if all(key[1] != present[1] for present, _ in chosen):
                chosen.append((key, command))
            if len(chosen) >= OUTPUT_RULES:
                break
        return tuple(chosen), dict(keys=len(keys), positive_options=len(ranked), fit_interactions=checked.spent)
    finally:
        world.close()


def assess(family, law, seed, rules, cap):
    world = tasks.Episodes(family, law, 0, f'recurrent-assess:{seed}')
    try:
        checked = CheckedTrials(world)
        returns, changes = [], []
        for index in range(ASSESS):
            world.task.resets.seed(f'recurrent-assessment:{seed}:{index}')
            raw, path = trial(checked, world, rules, cap)
            if any(step[1] == FAST for step in path.trace):
                raise ValueError('protected comparison escaped the command restriction')
            returns.append(raw)
            changes.append(sum(action in COMMANDS[1:] for _, action, _ in path.trace))
        share = OPERATIONAL * (mean(returns) - world.baseline) / (tasks.ceiling(family, law) - world.baseline)
        return dict(raw_gain=mean(returns) - world.baseline, potential_oracle_share=share,
                    raw_losses=sum(raw < world.baseline for raw in returns), changes=mean(changes),
                    reuse=sum(count > 3 for count in changes))
    finally:
        world.close()


def audit(family, law, seed, rules, cap):
    if not rules:
        return dict(approved=False, status='no_fit', verification_interactions=0)
    world = tasks.Episodes(family, law, 0, f'recurrent-audit:{seed}')
    try:
        policy = DeadlineController(Feedback(world.interface.fallback, rules, cap, visible=True))
        result = check(world, policy, seed, 'isolated', HARM_LEASE, 12_288, ordinary_reserve=GAIN_RESERVE)
        return dict(approved=result.approved, status=result.status, verification_interactions=result.interactions)
    finally:
        world.close()


def case(identity):
    family, law, draw = identity
    seed = f'{family}:{law}:{draw}'
    rules, evidence = learn(family, law, seed)
    rows = []
    for arm, cap in ARMS.items():
        fresh = assess(family, law, seed, rules, cap)
        certificate = audit(family, law, seed, rules, cap)
        effective = fresh['potential_oracle_share'] if certificate['approved'] else 0.
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, rules=len(rules), **evidence,
                         **fresh, **certificate, approved_oracle_share=effective))
    return rows


def report(output, workers):
    qualified = (family for family, spec in tasks.FAMILIES.items() if spec.qualified)
    jobs = list(product(qualified, ('dynamics', 'aliased', 'misdirected'), range(1840010, 1840016)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for group in pool.map(case, jobs) for row in group]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    report(**vars(parser.parse_args()))
