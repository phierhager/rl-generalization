"""Isolate temporal coordination from command frequencies in disclosed continuous tasks."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.continual_panel import ContinualEpisodes
from wide_transfer.core import episode, select
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.envelope_panel import EnvelopeEpisodes
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.repeated_action_fit import RepeatedActionFit
from wide_transfer.structured_panel import StructuredEpisodes


WORLDS = {"ball_in_cup": EnvelopeEpisodes, "point_mass": ContinualEpisodes, "reacher": StructuredEpisodes}
ARMS = ("repeated_action_bank", "coordinated", "shuffled")
DRAWS = range(899800, 899812)
SHARDS = 4
AUDIT = 4096
SCORES = 32


class Program(Controller):
    def __init__(self, commands, fallback):
        super().__init__(Representation(), fallback)
        self.commands = commands

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1:
            return self.fallback
        return int(self.commands[len(self.commands) - remaining + 1])


def schedules(interface, seed):
    length = interface.horizon - 1
    catalogue = np.asarray(interface.feedback_pairs)
    rng = np.random.default_rng(Random(seed).getrandbits(64))
    times = np.arange(length)[:, None]
    actions = set(interface.protected) - {interface.fallback}
    if not catalogue.size or not set(catalogue.ravel()) <= actions:
        raise ValueError("the numerical action interface has no protected actuator contrasts")
    for _ in range(BUDGET.fit // (interface.horizon + 1)):
        phases = rng.uniform(-np.pi, np.pi, len(catalogue))
        magnitude = rng.uniform(0.10, 1.0, len(catalogue))
        period = np.exp(rng.uniform(np.log(8), np.log(length)))
        drive = magnitude * np.sin(2 * np.pi * times / period + phases)
        drive += rng.uniform(-0.30, 0.30, len(catalogue))
        axis = np.abs(drive).argmax(axis=1)
        sign = (drive[np.arange(length), axis] > 0).astype(int)
        coordinated = catalogue[axis, sign]
        yield coordinated, rng.permutation(coordinated)


def explore(world, seed, arm):
    base = world.interface.fixed_retreat
    fallback = world.interface.fallback
    if arm == ARMS[0]:
        fit = RepeatedActionFit(world.interface, seed, base)
        fit.advance(world, BUDGET.fit, BUDGET.fit)
        return {name: DeadlineController(policy) for name, policy in fit.bank().items()}, fit.trials

    candidates, trials = [], []
    for index, (coordinated, permuted) in enumerate(schedules(world.interface, seed)):
        selected = permuted if arm == "shuffled" else coordinated
        policy = DeadlineController(Program(selected, fallback))
        trial = episode(world, BUDGET.fit, policy)
        trials.append(trial)
        if trial.returned > base:
            candidates.append((len(trial.trace), index, policy))
    bank = {str(index): policy for _, index, policy in sorted(candidates)[:4]}
    return bank, trials


def variant(family, draw, arm):
    seed = f"coherent-programs:{family}:{draw}"
    factory = WORLDS[family]

    def world(phase):
        return factory(family, "stationary", 0, f"{phase}:{seed}")

    training = world("training")
    try:
        base = training.interface.fixed_retreat
        bank, trials = explore(training, seed, arm)
        interactions = training.spent
        public = {token for trial in trials for token in (trial.observation, *(outcome.observation for _, _, outcome in trial.trace))}
        successes = [trial for trial in trials if trial.returned > base]
        first_hit = successes[0].start + len(successes[0].trace) + 1 if successes else None
    finally:
        training.close()

    row = dict(family=family, draw=draw, arm=arm, fit_interactions=interactions, fit_episodes=len(trials),
               first_hit=first_hit, positive_trials=len(successes), public_tokens=len(public),
               candidates=len(bank), approved=False, value=base, released=base, audit_interactions=0)
    if not bank:
        return row

    screening = world("screening")
    try:
        selected, _ = select(screening, bank, BUDGET.screen)
        candidate = bank[selected]
    finally:
        screening.close()
    checking = world("checking")
    try:
        reference = Controller(Representation(), checking.interface.fallback)
        proof = normalized_audit(checking, candidate, reference, AUDIT, 1, 0.0)
        row["audit_interactions"] = checking.spent
    finally:
        checking.close()
    evaluation = world("evaluation")
    try:
        cap = evaluation.interface.horizon + 1
        value = mean(episode(evaluation, evaluation.spent + cap, candidate).returned for _ in range(SCORES))
    finally:
        evaluation.close()
    approved = proof["bound"] > 0
    row.update(approved=approved, value=value, released=value if approved else base)
    return row


def develop(family, shard, output):
    rows = [variant(family, draw, arm) for draw in DRAWS[shard::SHARDS] for arm in ARMS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        summary.append(dict(family=family, arm=arm, draws=len(group),
                            discoveries=sum(row["first_hit"] is not None for row in group),
                            approved=sum(row["approved"] for row in group),
                            **{name: mean(row[name] for row in group) for name in
                               ("fit_interactions", "fit_episodes", "positive_trials", "public_tokens", "value", "released")}))
    write_csv(output / "coherent-programs.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
