"""Compare action durations at the same exploration and independent-audit budgets."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.core import episode, select
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.envelope_panel import EnvelopeEpisodes
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.repeated_action_fit import RepeatedActionFit
from wide_transfer.structured_panel import StructuredEpisodes
from wide_transfer.temporal_effects import DURATIONS, TemporalEffects


FAMILIES = ("reacher", "ball_in_cup")
ARMS = ("repeated_action_bank", "iterated_effects", "direct_effects")
DRAWS = range(898000, 898012)


class NumericalReadout:
    def __init__(self, family, source, capture=False):
        constructor = StructuredEpisodes if family == "reacher" else EnvelopeEpisodes
        self.world = constructor(family, "stationary", 0, source)
        self.interface = self.world.interface
        task = self.world.task
        self.commands = np.asarray(getattr(task, "commands", task.actions))
        self.capture, self.logs = capture, {}
        read = task.read

        def observer(observation, regime, active):
            self.current = np.concatenate([np.asarray(field).ravel() for field in observation.values()])
            if self.capture:
                self.history.append(self.current)
            return read(observation, regime, active)

        task.read = observer

    @property
    def spent(self):
        return self.world.spent

    def reset(self):
        if self.capture:
            self.history = self.logs[self.spent] = []
        return self.world.reset()

    def step(self, action):
        return self.world.step(action)

    def truncate(self):
        self.world.truncate()

    def close(self):
        self.world.close()


def examples(trials, observations, baseline):
    evidence = {duration: ([], [], []) for duration in DURATIONS}
    goals, counts = ([], []), defaultdict(set)
    for index, trial in enumerate(trials):
        fold, states = index % 3, observations[trial.start]
        commands = [action for _, action, _ in trial.trace[:len(states) - 1]]
        if fold < 2 and trial.returned > baseline:
            goals[fold].append(states[-1])
        repeat = 0
        current = None
        for endpoint, action in enumerate(commands, 1):
            repeat = repeat + 1 if action == current else 1
            current = action
            for duration in DURATIONS:
                if duration <= repeat:
                    evidence[duration][fold].append((states[endpoint - duration], action, states[endpoint]))
                    counts[duration, fold].add(index)
    for duration in DURATIONS:
        for fold in range(3):
            if len(counts[duration, fold]) < 3:
                evidence[duration][fold].clear()
    return evidence, goals


class Steering:
    representation = Representation()

    def __init__(self, world, effect, direct):
        self.world, self.effect, self.direct = world, effect, direct
        self.fallback = world.interface.fallback
        self.guards, self.table, self.left = {}, {}, 0

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1:
            return self.fallback
        if remaining == self.world.interface.horizon:
            self.left = 0
        if self.left == 0:
            move = self.effect.plan(self.world.current, remaining, self.direct)
            if move is None:
                return self.fallback
            self.command, self.left = move
        self.left -= 1
        return self.command


def compare(family, seed, bank, effect, arm):
    screen_cost = 0
    if arm == ARMS[0]:
        screening = NumericalReadout(family, f"screening:{seed}")
        try:
            name, _ = select(screening, bank, BUDGET.screen)
            policy = bank[name]
            screen_cost = screening.spent
        finally:
            screening.close()
    checking = NumericalReadout(family, f"checking:{seed}")
    reference = Controller(Representation(), checking.interface.fallback)
    baseline = checking.interface.fixed_retreat
    try:
        if arm != ARMS[0]:
            if not effect.valid:
                return dict(admitted=False, value=baseline, released=baseline, interactions=0, screening=0)
            policy = DeadlineController(Steering(checking, effect, arm == ARMS[2]))
        proof = normalized_audit(checking, policy, reference, 4096, 1, 0.0)
        interactions = checking.spent
    finally:
        checking.close()
    evaluator = NumericalReadout(family, f"evaluation:{seed}")
    try:
        if arm != ARMS[0]:
            policy = DeadlineController(Steering(evaluator, effect, arm == ARMS[2]))
        cap = evaluator.interface.horizon + 1
        value = mean(episode(evaluator, evaluator.spent + cap, policy).returned for _ in range(24))
    finally:
        evaluator.close()
    admitted = proof["bound"] > 0
    return dict(admitted=admitted, value=value, released=value if admitted else baseline, interactions=interactions,
                screening=screen_cost)


def case(family, draw):
    seed = f"multi-step-effects:{family}:{draw}"
    world = NumericalReadout(family, f"protected:{seed}", capture=True)
    try:
        fit = RepeatedActionFit(world.interface, seed, world.interface.fixed_retreat)
        fit.advance(world, BUDGET.fit, BUDGET.fit)
        bank = {name: DeadlineController(policy) for name, policy in fit.bank().items()}
        evidence, goals = examples(fit.trials, world.logs, world.interface.fixed_retreat)
        effect = TemporalEffects(evidence, goals, world.commands)
    finally:
        world.close()
    for arm in ARMS:
        error = {} if arm == ARMS[0] else {f"errors_{duration}": effect.held_out.get((duration, arm == ARMS[2]))
                 if effect.valid else None for duration in DURATIONS}
        yield dict(draw=draw, family=family, arm=arm, identified=effect.valid, goals=sum(map(len, goals)),
                   **compare(family, seed, bank, effect, arm), **error)


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::4] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        errors = {f"errors_{duration}": [row.get(f"errors_{duration}") for row in group if row.get(f"errors_{duration}") is not None]
                  for duration in DURATIONS}
        summary.append(dict(family=family, arm=arm, draws=len(group), **{field: sum(row[field] for row in group)
                            for field in ("identified", "admitted")}, **{field: mean(row[field] for row in group)
                            for field in ("goals", "value", "released", "interactions", "screening")},
                            **{key: mean(values) if values else None for key, values in errors.items()}))
    write_csv(output / "temporal-effects.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
