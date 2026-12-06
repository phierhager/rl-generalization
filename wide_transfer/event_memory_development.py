"""Test learned memory of persistent action effects with the same exploration data."""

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
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.factored_development import Example, Readouts, ReturnPolicy, fit_value
from wide_transfer.typed_portfolio import PortfolioFit


DRAWS = range(790000, 790016)
ARMS = ("typed", "current", "initial_cue", "event_memory")


def event(before, action, after):
    positions = np.flatnonzero(before != after)
    if not 0 < len(positions) <= 8:
        return None
    effect = sorted((int(before[i]), int(after[i])) for i in positions)
    return action, tuple(effect)


def learn_events(trials, world):
    counts = defaultdict(list)
    total, successes = 0, 0
    for trial in trials:
        if not trial.trace or not trial.trace[-1][2].done:
            continue
        readouts = world.logs[trial.start]
        seen = {event(readouts[index][1], action, readouts[index + 1][1])
                for index, (_, action, outcome) in enumerate(trial.trace) if not outcome.done}
        succeeded = trial.returned > world.baseline
        total += 1
        successes += succeeded
        for observed in seen - {None}:
            counts[observed].append(succeeded)
    prior = (successes + 1) / (total + 2)

    def importance(key):
        outcomes = counts[key]
        rate = (sum(outcomes) + 1) / (len(outcomes) + 2)
        return abs(rate - prior) * len(outcomes) ** 0.5

    ranked = sorted((key for key, outcomes in counts.items() if len(outcomes) >= 3),
                    key=lambda key: (-importance(key), key))
    return {key: index for index, key in enumerate(ranked[:12])}


def add_memory(readout, mode, initial, seen):
    token, raw = readout
    if mode == "event_memory":
        return token, np.concatenate((raw, seen))
    if mode == "initial_cue":
        return token, np.concatenate((raw, initial))
    return readout


def train_examples(trials, world, mode, events):
    rows = []
    for trial in trials:
        if not trial.trace or not trial.trace[-1][2].done:
            continue
        readouts = world.logs[trial.start]
        initial = readouts[0][1]
        seen = np.zeros(len(events), dtype=np.int64)
        weight = len(trial.trace) ** -0.5
        for index, (remaining, action, outcome) in enumerate(trial.trace):
            if action != world.interface.fallback:
                observation = add_memory(readouts[index], mode, initial, seen)
                rows.append(Example((*observation, remaining), action, trial.returned, weight, None, outcome.reward))
            if not outcome.done:
                key = event(readouts[index][1], action, readouts[index + 1][1])
                if key in events:
                    seen[events[key]] = 1
    return rows


class MemoryReadouts(Readouts):
    def __init__(self, mode, events, seed):
        super().__init__("doorkey", seed)
        self.memory_mode = mode
        self.events = events

    def reset(self):
        token = super().reset()
        self.initial_readout = self.raw = self.current[1]
        self.seen = np.zeros(len(self.events), dtype=np.int64)
        self.current = add_memory(self.current, self.memory_mode, self.initial_readout, self.seen)
        return token

    def step(self, action):
        executed, outcome = super().step(action)
        if executed != self.interface.fallback:
            raw = self.current[1]
            key = event(self.raw, executed, raw)
            if key in self.events:
                self.seen[self.events[key]] = 1
            self.raw = raw
            self.current = add_memory(self.current, self.memory_mode, self.initial_readout, self.seen)
        return executed, outcome


def case(draw):
    seed = f"event-memory:doorkey:{draw}"
    world = Readouts("doorkey", f"training:{seed}", capture=True)
    reference = Controller(Representation(), world.interface.fallback)
    try:
        baseline = episode(world, 2, reference).returned
        model = PortfolioFit(world.interface, seed, baseline)
        model.advance(world, BUDGET.fit, effort=BUDGET.fit - world.spent)
        events = learn_events(model.trials, world)
        typed = {name: DeadlineController(policy) for name, policy in model.bank().items()}
        models = {arm: fit_value(train_examples(model.trials, world, arm, events), world.interface, True)
                  for arm in ARMS[1:]}
    finally:
        world.close()

    for arm in ARMS:
        check = MemoryReadouts(arm, events, f"checking:{seed}")
        try:
            candidates = typed if arm == "typed" else {arm: DeadlineController(ReturnPolicy(check, models[arm]))}
            name, _ = select(check, candidates, BUDGET.screen)
            proof = normalized_audit(check, candidates[name], reference, BUDGET.initial - BUDGET.fit, 1, 0.0)
        finally:
            check.close()
        validation = MemoryReadouts(arm, events, f"validation:{seed}")
        try:
            candidate = typed[name] if arm == "typed" else DeadlineController(ReturnPolicy(validation, models[arm]))
            horizon = validation.interface.horizon
            value = mean(episode(validation, validation.spent + horizon + 1, candidate).returned for _ in range(32))
        finally:
            validation.close()
        approved = proof["reason"] == "gain"
        yield dict(draw=draw, arm=arm, vocabulary=len(events), approved=approved, value=value,
                   gain=(value - baseline) / (1 - baseline) if approved else 0.0)


def develop(shard, output):
    rows = [row for draw in DRAWS[shard::2] for row in case(draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        summary.append(dict(arm=arm, draws=len(group), approved=sum(row["approved"] for row in group),
                            value=mean(row["value"] for row in group), gain=mean(row["gain"] for row in group),
                            vocabulary=mean(row["vocabulary"] for row in group)))
    write_csv(output / "event-memory.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.shard, args.output)
