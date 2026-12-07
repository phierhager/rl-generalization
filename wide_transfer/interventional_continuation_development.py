"""Compare continuation matching with measured outcomes of earlier splices."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Representation
from wide_transfer.coherent_program_development import schedules
from wide_transfer.continuation_development import Demonstration, scales
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.program_bank_development import WORLDS, checked
from wide_transfer.spatial_fit import ContextPulse


ARMS = ("intact", "nearest_splice", "measured_splice")
DRAWS = range(900160, 900168)
SHARDS = 2
RESETS = 32
MAX_DEMONSTRATIONS = 4
FIT_LIMIT = BUDGET.fit // 2


@dataclass(frozen=True)
class Continuation:
    donor: int
    commands: tuple
    difference: np.ndarray

    @property
    def distance(self):
        return float(self.difference[:-2] @ self.difference[:-2])


def discover(world, seed):
    floor = world.interface.fixed_retreat
    horizon, fallback = world.interface.horizon, world.interface.fallback
    examples, states = [], []
    for commands, _ in schedules(world.interface, seed):
        if world.spent + horizon + 1 > FIT_LIMIT:
            break
        controller = DeadlineController(ContextPulse(commands, horizon, fallback))
        trial = episode(world, FIT_LIMIT, controller)
        observations = np.asarray(world.logs[trial.start])
        states.extend(observations)
        if trial.returned > floor:
            actions = tuple(action for _, action, _ in trial.trace)
            if len(observations) != len(actions) + 1:
                raise ValueError("a positive continuation needs aligned public observations")
            examples.append(Demonstration(observations[:-1], actions))
    selected = sorted(examples, key=lambda trace: len(trace.actions))[:MAX_DEMONSTRATIONS]
    return selected, scales(states), len(examples)


class BranchBank:
    def __init__(self, examples, scale, horizon):
        self.examples, self.scale, self.horizon = examples, scale, horizon
        self.starts = np.asarray([trace.states[0] / scale for trace in examples])
        self.samples = [[] for _ in examples]

    def carrier(self, state):
        return int(np.square(self.starts - state / self.scale).sum(axis=1).argmin())

    def options(self, state, remaining, original, age):
        candidates = []
        for donor, trace in enumerate(self.examples):
            if donor == original:
                point = age
            else:
                eligible = np.arange(max(0, len(trace.actions) - remaining + 1), len(trace.actions), 4)
                if not len(eligible):
                    continue
                difference = (trace.states[eligible] - state) / self.scale
                point = int(eligible[np.square(difference).sum(axis=1).argmin()])
            residual = (trace.states[point] - state) / self.scale
            duration = len(trace.actions) - point
            context = np.r_[residual, age / self.horizon, duration / self.horizon]
            candidates.append(Continuation(donor, trace.actions[point:], context))
        return candidates

    def measured(self, option):
        samples = self.samples[option.donor]
        contexts, successes = zip(*samples, strict=True)
        distances = np.square(np.asarray(contexts) - option.difference).sum(axis=1)
        weights = 1 / (1 + distances)
        return float((0.5 + weights @ successes) / (1 + weights.sum()))


class BranchControl:
    representation = Representation()

    def __init__(self, world, bank, arm):
        self.world, self.bank, self.arm = world, bank, arm
        self.horizon, self.fallback = world.interface.horizon, world.interface.fallback
        self.guards, self.table = {}, {}

    def action(self, context, remaining, abort=False):
        age = self.horizon - remaining
        if not age:
            self.choice, self.original = None, None
            self.start, self.branch = self.world.current.copy(), None
            if self.bank.examples:
                self.original = self.bank.carrier(self.start)
                self.commands = self.bank.examples[self.original].actions
                self.cut = max(1, len(self.commands) // 2)
        if abort or remaining <= 1 or self.original is None:
            return self.fallback
        if age == self.cut and age < len(self.commands):
            self.branch = self.world.current.copy()
            options = self.bank.options(self.branch, remaining, self.original, age)
            original = next(option for option in options if option.donor == self.original)
            choice = original
            if self.arm == "measured_splice":
                measured = [option for option in options if self.bank.samples[option.donor]]
                if self.bank.samples[self.original]:
                    choice = max(measured, key=lambda option: (self.bank.measured(option), option.donor == self.original))
            elif self.arm == "nearest_splice":
                choice = min(options, key=lambda option: (option.distance, option.donor != self.original))
            elif isinstance(self.arm, int):
                choice = next((option for option in options if option.donor == self.arm), original)
            self.choice = choice
            self.commands = (*self.commands[:age], *choice.commands)
        if age >= len(self.commands):
            return self.fallback
        return int(self.commands[age])


def measure(world, bank, floor):
    count = 0
    while bank.examples and world.spent + world.interface.horizon + 1 <= BUDGET.fit - FIT_LIMIT:
        policy = BranchControl(world, bank, count % len(bank.examples))
        trace = episode(world, BUDGET.fit - FIT_LIMIT, DeadlineController(policy))
        if policy.choice is not None:
            option = policy.choice
            bank.samples[option.donor].append((option.difference, trace.returned > floor))
        count += 1
    return count


def evaluate(make, family, seed, bank, arm):
    world = make(family, f"evaluation:{seed}")
    try:
        policy = BranchControl(world, bank, arm)
        wrapped = DeadlineController(policy)
        cap = world.interface.horizon + 1
        rows = []
        for _ in range(RESETS):
            value = episode(world, world.spent + cap, wrapped).returned
            choice = None if policy.choice is None else policy.choice.donor
            rows.append((value, choice, policy.original, policy.start, policy.branch))
        return rows
    finally:
        world.close()


def case(family, draw):
    make = WORLDS[family]
    seed = f"interventional-continuations:{family}:{draw}"
    training = make(family, f"discovery:{seed}", capture=True)
    try:
        floor, horizon = training.interface.fixed_retreat, training.interface.horizon
        examples, scale, successes = discover(training, seed)
        bank = BranchBank(examples, scale, horizon)
        fit_steps = training.spent
    finally:
        training.close()

    experiments = make(family, f"experiments:{seed}")
    try:
        trials = measure(experiments, bank, floor)
        probe_steps = experiments.spent
    finally:
        experiments.close()
    if fit_steps + probe_steps > BUDGET.fit:
        raise ValueError("branch discovery and measurements exceeded the shared fitting budget")

    scored = {arm: evaluate(make, family, seed, bank, arm) for arm in (*ARMS, *range(len(examples)))}
    for group in zip(*scored.values(), strict=True):
        origin = group[0]
        for row in group[1:]:
            if origin[2] != row[2] or not all(np.array_equal(a, b) for a, b in zip(origin[3:], row[3:], strict=True)):
                raise ValueError("branch policies must see identical histories before their intervention")
    feasible = [scored["intact"], *(scored[index] for index in range(len(examples)))]
    oracle = mean(max(row[0] for row in pair) for pair in zip(*feasible, strict=True))
    for arm in ARMS:
        checking = make(family, f"checking:{seed}")
        try:
            approved = checked(checking, DeadlineController(BranchControl(checking, bank, arm)))
        finally:
            checking.close()
        rows = scored[arm]
        value = mean(row[0] for row in rows)
        yield dict(family=family, draw=draw, arm=arm, fit_steps=fit_steps, probe_steps=probe_steps,
                   probe_episodes=trials, positive_demonstrations=successes, approved=approved, value=value,
                   released=value if approved else floor, branch_oracle=oracle,
                   switches=sum(row[1] is not None and row[1] != row[2] for row in rows) / RESETS)


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::SHARDS] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        cells.append(dict(family=family, arm=arm, draws=len(group), approved=sum(row["approved"] for row in group),
                          **{field: mean(row[field] for row in group) for field in
                             ("fit_steps", "probe_steps", "probe_episodes", "positive_demonstrations", "value", "released",
                              "branch_oracle", "switches")}))
    write_csv(output / "interventional-continuation.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
