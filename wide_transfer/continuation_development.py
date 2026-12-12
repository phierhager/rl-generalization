"""Test switching to a demonstrated continuation when the observed response drifts."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Representation
from wide_transfer.coherent_program_development import schedules
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.program_bank_development import ResetChoice, WORLDS, checked
from wide_transfer.spatial_fit import ContextPulse


DRAWS = range(899870, 899878)
SHARDS = 2
EVALUATION_RESETS = 32
ARMS = ("reset_only", "checked_continuation")


@dataclass(frozen=True)
class Demonstration:
    states: np.ndarray
    actions: tuple[int, ...]


def protected_data(world, seed):
    base = world.interface.fixed_retreat
    horizon, retreat = world.interface.horizon, world.interface.fallback
    paths, starts, rewards, traces, visited = [], [], [], [], []
    for plan, _ in schedules(world.interface, seed):
        trial = episode(world, BUDGET.fit, DeadlineController(ContextPulse(plan, horizon, retreat)))
        observations = np.asarray(world.logs[trial.start])
        paths.append(plan)
        starts.append(observations[0])
        rewards.append(trial.returned)
        visited.extend(observations)
        if trial.returned > base:
            actions = tuple(action for _, action, _ in trial.trace)
            if len(observations) != len(actions) + 1:
                raise ValueError("a successful demonstration is missing aligned public observations")
            traces.append(Demonstration(observations[:-1], actions))
    return tuple(paths), np.asarray(starts), np.asarray(rewards), traces, np.asarray(visited)


def scales(states):
    lower, upper = np.quantile(states, (0.1, 0.9), axis=0)
    return np.maximum(upper - lower, 0.025)


class ContinuationBank:
    def __init__(self, demonstrations, scale):
        self.traces = demonstrations
        self.scale = scale
        self.anchors = [(index, phase) for index, trajectory in enumerate(demonstrations)
                        for phase in range(0, len(trajectory.actions), 4)]
        self.points = np.asarray([demonstrations[index].states[phase] for index, phase in self.anchors])
        self.times = np.asarray([len(demonstrations[index].actions) - phase for index, phase in self.anchors])
        self.groups = np.asarray([index for index, _ in self.anchors])
        holdouts = []
        for index, trace in enumerate(demonstrations):
            reference = self.points[self.groups != index]
            if len(reference):
                measured = trace.states[::4]
                distances = np.sum(np.square((measured[:, None] - reference[None, :]) / scale), axis=-1)
                holdouts.extend(distances.min(axis=1))
        self.radius = float(np.quantile(holdouts, .90)) if holdouts else None

    def lookup(self, state, remaining):
        candidates = np.flatnonzero(self.times < remaining)
        if not len(candidates) or self.radius is None:
            return None
        differences = np.sum(np.square((self.points[candidates] - state) / self.scale), axis=1)
        selected = differences.argmin()
        return self.anchors[candidates[selected]] if differences[selected] <= self.radius else None


class CheckedContinuation:
    representation = Representation()

    def __init__(self, world, bank):
        self.world, self.bank = world, bank
        self.fallback = world.interface.fallback
        self.table, self.guards = {}, {}
        self.index = self.phase = None
        self.switches = self.unresolved = 0

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1:
            return self.fallback
        if remaining == self.world.interface.horizon:
            self.index = self.phase = None
            self.switches = self.unresolved = 0
        state = self.world.current
        trace = self.bank.traces[self.index] if self.index is not None else None
        if trace is not None and self.phase < len(trace.actions):
            expected = trace.states[self.phase]
            if np.square((state - expected) / self.bank.scale).sum() <= self.bank.radius:
                action = trace.actions[self.phase]
                self.phase += 1
                return action
        matched = self.bank.lookup(state, remaining)
        if matched is None:
            self.unresolved += 1
            return self.fallback
        self.switches += self.index is not None
        self.index, self.phase = matched
        action = self.bank.traces[self.index].actions[self.phase]
        self.phase += 1
        return action


def case(family, draw):
    factory = WORLDS[family]
    seed = f"checked-continuations:{family}:{draw}"
    training = factory(family, f"training:{seed}", capture=True)
    try:
        baseline = training.interface.fixed_retreat
        paths, starts, rewards, traces, visited = protected_data(training, seed)
        spent = training.spent
    finally:
        training.close()
    successes = np.flatnonzero(rewards > baseline)
    reset_scale = scales(starts)
    bank = ContinuationBank(traces, scales(visited))

    def controller(world, arm):
        if arm == "checked_continuation" and bank.radius is not None:
            return DeadlineController(CheckedContinuation(world, bank))
        return DeadlineController(ResetChoice(world, paths, starts, successes, reset_scale))

    for arm in ARMS:
        checking = factory(family, f"checking:{seed}")
        try:
            approved = checked(checking, controller(checking, arm))
        finally:
            checking.close()
        evaluation = factory(family, f"evaluation:{seed}")
        try:
            candidate = controller(evaluation, arm)
            cap = evaluation.interface.horizon + 1
            returns, switches, retreats = [], [], []
            for _ in range(EVALUATION_RESETS):
                trial = episode(evaluation, evaluation.spent + cap, candidate)
                returns.append(trial.returned)
                switches.append(getattr(candidate.base, "switches", 0))
                retreats.append(getattr(candidate.base, "unresolved", 0))
        finally:
            evaluation.close()
        value = mean(returns)
        yield dict(family=family, draw=draw, arm=arm, protected_spent=spent, demonstrations=len(traces),
                   anchors=len(bank.anchors), support_radius=bank.radius, approved=approved,
                   value=value, released=value if approved else baseline, switches=mean(switches), retreats=mean(retreats))


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::SHARDS] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        summary.append(dict(family=family, arm=arm, draws=len(group), approved=sum(row["approved"] for row in group),
            **{name: mean(row[name] for row in group) for name in
               ("protected_spent", "demonstrations", "anchors", "value", "released", "switches", "retreats")}))
    write_csv(output / "continuations.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
