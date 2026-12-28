"""Measure reset-conditioned headroom in the same continuous program bank."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.coherent_program_development import AUDIT, schedules
from wide_transfer.core import episode, select
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.episode_response_development import NumericalEpisodes
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.temporal_effect_development import NumericalReadout


WORLDS = {"ball_in_cup": NumericalReadout, "point_mass": NumericalEpisodes, "reacher": NumericalReadout}
DRAWS = range(899850, 899858)
SHARDS = 2
EVALUATION_RESETS = 24


def collect(factory, family, source):
    world = factory(family, source, capture=True)
    try:
        base = world.interface.fixed_retreat
        commands, reset_states, rewards, lengths = [], [], [], []
        for path, _ in schedules(world.interface, source):
            controller = ContextPulse(path, world.interface.horizon, world.interface.fallback)
            trace = episode(world, BUDGET.fit, DeadlineController(controller))
            commands.append(path)
            reset_states.append(world.logs[trace.start][0])
            rewards.append(trace.returned)
            lengths.append(len(trace.trace))
        interactions = world.spent
    finally:
        world.close()
    return tuple(commands), np.asarray(reset_states), np.asarray(rewards), np.asarray(lengths), interactions, base


class ResetChoice:
    representation = Representation()

    def __init__(self, world, paths, starts, successes, scale):
        self.world, self.paths, self.starts, self.successes, self.scale = world, paths, starts, successes, scale
        self.horizon, self.fallback = world.interface.horizon, world.interface.fallback
        self.table, self.guards, self.current = {}, {}, None

    def choice(self, observation):
        if not len(self.successes):
            return None
        distance = (self.starts[self.successes] - observation) / self.scale
        index = np.square(distance).sum(axis=1).argmin()
        return int(self.successes[index])

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1:
            return self.fallback
        if remaining == self.horizon:
            self.current = self.choice(self.world.current)
        if self.current is None:
            return self.fallback
        return int(self.paths[self.current][self.horizon - remaining])


def evaluate_programs(factory, family, source, paths):
    scores, expected_starts = [], None
    for path in paths:
        world = factory(family, source, capture=True)
        try:
            horizon = world.interface.horizon
            policy = DeadlineController(ContextPulse(path, horizon, world.interface.fallback))
            values, starts = [], []
            for _ in range(EVALUATION_RESETS):
                trace = episode(world, world.spent + horizon + 1, policy)
                values.append(trace.returned)
                starts.append(world.logs[trace.start][0])
            sampled = np.asarray(starts)
            if expected_starts is None:
                expected_starts = sampled
            elif not np.array_equal(sampled, expected_starts):
                raise ValueError("programs must share identical independent reset observations")
            scores.append(values)
        finally:
            world.close()
    return expected_starts, np.asarray(scores).T


def checked(world, candidate):
    reference = Controller(Representation(), world.interface.fallback)
    proof = normalized_audit(world, candidate, reference, AUDIT, 1, 0.0)
    return proof["bound"] > 0


def case(family, draw):
    factory = WORLDS[family]
    seed = f"program-bank-headroom:{family}:{draw}"
    paths, starts, rewards, lengths, interactions, baseline = collect(factory, family, f"training:{seed}")
    scale = np.maximum(np.quantile(starts, .9, axis=0) - np.quantile(starts, .1, axis=0), .025)
    positives = np.flatnonzero(rewards > baseline)
    shortlisted = positives[np.argsort(lengths[positives], kind="stable")[:4]]
    independent_starts, values = evaluate_programs(factory, family, f"evaluation:{seed}", paths)
    row = dict(family=family, draw=draw, fit_interactions=interactions, programs=len(paths),
               positive_programs=len(positives), bank_oracle=float(values.max(axis=1).mean()),
               bank_best_fixed=float(values.mean(axis=0).max()),
               positive_oracle=baseline, shortlisted_oracle=baseline, static_value=baseline, static_release=baseline,
               conditioned_value=baseline, conditioned_release=baseline, static_approved=False, conditioned_approved=False)
    if not len(positives):
        return row
    row["positive_oracle"] = float(values[:, positives].max(axis=1).mean())
    row["shortlisted_oracle"] = float(values[:, shortlisted].max(axis=1).mean())

    screen = factory(family, f"screening:{seed}")
    try:
        horizon, retreat = screen.interface.horizon, screen.interface.fallback
        bank = {str(i): DeadlineController(ContextPulse(paths[i], horizon, retreat)) for i in shortlisted}
        selected, _ = select(screen, bank, BUDGET.screen)
    finally:
        screen.close()

    static = factory(family, f"checking:{seed}")
    try:
        row["static_approved"] = checked(static, bank[selected])
    finally:
        static.close()
    conditional = factory(family, f"checking:{seed}")
    try:
        choose = ResetChoice(conditional, paths, starts, positives, scale)
        row["conditioned_approved"] = checked(conditional, DeadlineController(choose))
        indices = [choose.choice(state) for state in independent_starts]
    finally:
        conditional.close()
    row["static_value"] = float(values[:, int(selected)].mean())
    row["conditioned_value"] = float(values[np.arange(len(values)), indices].mean())
    if row["static_approved"]:
        row["static_release"] = row["static_value"]
    if row["conditioned_approved"]:
        row["conditioned_release"] = row["conditioned_value"]
    return row


def develop(family, shard, output):
    rows = [case(family, draw) for draw in DRAWS[shard::SHARDS]]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "program-bank.csv", [dict(family=family, draws=len(rows),
        static_approved=sum(row["static_approved"] for row in rows), conditioned_approved=sum(row["conditioned_approved"] for row in rows),
        **{name: mean(row[name] for row in rows) for name in
            ("fit_interactions", "programs", "positive_programs", "bank_oracle", "bank_best_fixed", "positive_oracle",
             "shortlisted_oracle", "static_value", "static_release", "conditioned_value", "conditioned_release")})])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
