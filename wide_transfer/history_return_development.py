"""Test whether chronological public history improves fitted-return decisions."""

import argparse
from csv import DictReader
from dataclasses import dataclass
from math import comb
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.adaptive_structure_learner import fit_probes
from wide_transfer.core import select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.panel import REGIMES
from wide_transfer.protected_monitor_development import actions_to_probe
from wide_transfer.public_readout_development import PublicVector, assess, expose_public
from wide_transfer.response_generalization_panel import NativeEpisodes, WITNESSES, lock
from wide_transfer.return_feedback_development import BLOCK, ITERATIONS, ReturnFit
from wide_transfer.structured_decisions import build_bank
from wide_transfer.transport_learner import CheckedTrials


ARMS = ("shared_bank", "current_readout", "chronological_history", "unpaired_history")
DRAWS, SHARDS = range(1090100, 1090108), 4
DECAYS = (.5, .9375)
WIDTH = 24
MIN_LIFT, ERROR = .025, .05


class Readout:
    def __init__(self, trials):
        observed = np.asarray([token.public for trial in trials for token in
                               (trial.observation, *(result.observation for _, _, result in trial.trace))
                               if isinstance(token, PublicVector)])
        if observed.ndim != 2 or not np.isfinite(observed).all():
            raise ValueError("a chronological readout requires finite public measurements")
        low, self.center, high = np.quantile(observed, (.1, .5, .9), axis=0)
        self.scale = np.maximum.reduce((high - low, .1 * np.ptp(observed, axis=0), np.full_like(low, 1e-8)))
        self.projection = np.eye(observed.shape[1])
        if observed.shape[1] > WIDTH:
            design = np.clip((observed - self.center) / self.scale, -3, 3)
            _, axes = np.linalg.eigh(design.T @ design)
            self.projection = axes[:, -WIDTH:]

    def __call__(self, token):
        return tuple(np.clip((token.public - self.center) / self.scale, -3, 3) @ self.projection)


@dataclass(frozen=True)
class Context:
    age: int
    current: tuple
    fast: tuple
    slow: tuple
    last: int
    donor: int


class History:
    def __init__(self, readout, horizon, actions, mode, seed, donors=()):
        self.readout, self.horizon, self.mode, self.donors = readout, horizon, mode, donors
        self.indices = {action: index for index, action in enumerate(actions)}
        self.previous = np.eye(len(actions) + 1)[:, :-1]
        self.random = Random(seed)

    def start(self, token):
        current = self.readout(token)
        donor = self.random.randrange(len(self.donors)) if self.donors else -1
        return Context(0, current, current, current, len(self.indices), donor)

    def advance(self, context, command, token):
        if command not in self.indices:
            return context
        current = self.readout(token)
        fast, slow = (tuple(decay * old + (1 - decay) * new for old, new in zip(past, current, strict=True))
                      for decay, past in zip(DECAYS, (context.fast, context.slow), strict=True))
        return Context(context.age + 1, current, fast, slow, self.indices[command], context.donor)

    @staticmethod
    def residual(context):
        return np.r_[context.fast, context.slow] - np.tile(context.current, 2)

    def traces(self, trials):
        for trial in trials:
            path = [self.start(trial.observation)]
            for _, command, result in trial.trace:
                path.append(self.advance(path[-1], command, result.observation))
            yield path

    def features(self, context):
        age = context.age / self.horizon
        current = np.asarray(context.current)
        basis = np.r_[1., age, age * age, current, age * current, self.previous[context.last]]
        if self.mode == "current_readout":
            return basis
        if self.mode == "chronological_history":
            return np.r_[basis, self.residual(context)]
        donor = self.donors[context.donor]
        memory = donor[context.age] if context.age < len(donor) else np.zeros(2 * len(current))
        return np.r_[basis, memory]


def transitions(trials, history, floor):
    current, following, commands, terminal, returns, groups = [], [], [], [], [], []
    for group, (trial, contexts) in enumerate(zip(trials, history.traces(trials), strict=True)):
        moves = trial.trace
        if not moves or (not moves[-1][2].done and moves[-1][0] > 1):
            continue
        returned = (max(trial.returned, floor) - floor) / (1 - floor) if moves[-1][0] > 1 else 0.
        for step, (remaining, command, _) in enumerate(moves):
            if command not in history.indices or remaining <= 1:
                continue
            done = step + BLOCK >= len(moves) or remaining <= BLOCK + 1
            current.append(history.features(contexts[step]))
            following.append(current[-1] if done else history.features(contexts[step + BLOCK]))
            commands.append(history.indices[command])
            terminal.append(done)
            returns.append(returned)
            groups.append(group)
    return tuple(np.asarray(column) for column in (current, following, commands, terminal, returns, groups))


def held_prediction(model, rows):
    current, _, commands, _, observed, groups = rows
    if not len(observed):
        return None, None
    support = model.support(current)
    indices = np.arange(len(commands))
    estimates = model.scores(current, support, False)[indices, commands]
    compatible = support[0][indices, commands]
    weights = 1 / np.bincount(groups)[groups]
    return float(np.average(np.square(estimates - observed), weights=weights)), float(np.average(compatible, weights=weights))


class HistoryPolicy:
    def __init__(self, history, model, actions, fallback):
        self.representation, self.model, self.actions, self.fallback = history, model, actions, fallback
        self.guards, self.table = {}, {}

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1:
            return self.fallback
        row = self.representation.features(context)[None, :]
        values = self.model.scores(row, self.model.support(row), False)[0]
        best = int(values.argmax())
        return self.actions[best] if values[best] > 0 else self.fallback


def compose(training, held, make_history, interface, actions):
    floor = interface.fixed_retreat
    rows = transitions(training, make_history("fit"), floor)
    _, following, _, terminal, observed, _ = rows
    if not len(observed):
        return Controller(Representation(), interface.fallback), None, None, len(observed)
    model = ReturnFit(rows, len(actions))
    model.regress(observed)
    error, coverage = held_prediction(model, transitions(held, make_history("held"), floor))
    support = model.support(following)
    for _ in range(ITERATIONS):
        continuation = model.scores(following, support, False).max(axis=1)
        model.regress(np.where(terminal, observed, continuation))
    return (DeadlineController(HistoryPolicy(make_history("evaluation"), model, actions, interface.fallback)),
            error, coverage, len(observed))


def case(family, regime, draw):
    seed = f"chronological-readout:{family}:{draw}"
    source = expose_public(NativeEpisodes(family, regime, 0, f"training:{seed}"))
    try:
        world = CheckedTrials(source)
        interface = world.interface
        actions = actions_to_probe(interface)
        fit, _ = fit_probes(world, f"learner:{seed}", BUDGET.fit, actions)
        if source.blocked or world.spent != BUDGET.fit:
            raise ValueError("common history probes violated their interaction or command limits")
        trials = [trial for trial in fit.trials if trial.trace and trial.trace[-1][2].done]
        if len(trials) < 8:
            raise ValueError("insufficient completed history trials for the fixed split")
        donor_trials = trials[::4]
        held = trials[3::4]
        training = [trial for number, trial in enumerate(trials) if number % 4 in (1, 2)]
        readout = Readout(training)
        encoder = History(readout, interface.horizon, actions, "chronological_history", seed)
        donors = tuple(tuple(encoder.residual(context) for context in path[:-1]) for path in encoder.traces(donor_trials))
    finally:
        source.close()

    screening = expose_public(NativeEpisodes(family, regime, 0, f"screening:{seed}"))
    try:
        bank = build_bank(fit)
        picked, _ = select(CheckedTrials(screening), bank, BUDGET.screen)
        if screening.blocked:
            raise ValueError("the shared policy bank used an unavailable command")
        proposals = {"shared_bank": (bank[picked], None, None, None)}
    finally:
        screening.close()

    for mode in ARMS[1:]:
        def make_history(stage):
            return History(readout, interface.horizon, actions, mode, f"{stage}:{seed}",
                           donors if mode == "unpaired_history" else ())

        proposals[mode] = compose(training, held, make_history, interface, actions)
    floor = interface.fixed_retreat
    for arm, (proposal, error, coverage, rows) in proposals.items():
        paid, count, approved, assessments = assess(NativeEpisodes, family, regime, seed, proposal)
        yield dict(family=family, regime=regime, draw=draw, arm=arm, fit_interactions=BUDGET.fit,
                   probe_gain=sum(trial.returned > floor for trial in trials), fit_rows=rows,
                   held_prediction_mse=error, held_supported=coverage, value=paid, approved=approved,
                   released=paid if approved else floor, commands=count, assessments=len(assessments),
                   assessment_losses=sum(trial.returned < floor for trial in assessments),
                   bank_screen_interactions=screening.spent if arm == "shared_bank" else 0)


def generate(family, shard, output):
    lock()
    rows = [row for draw in DRAWS[shard::SHARDS] for regime in REGIMES for row in case(family, regime, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


def matched_lift(indexed):
    comparisons = ("current_readout", "unpaired_history")
    tail = ERROR / (len(WITNESSES) * len(comparisons))
    for family in WITNESSES:
        for control in comparisons:
            deltas, errors = [], []
            for draw in DRAWS:
                paired = [(indexed[family, regime, draw, "chronological_history"], indexed[family, regime, draw, control])
                          for regime in REGIMES]
                deltas.append(mean(float(a["released"]) - float(b["released"]) for a, b in paired))
                errors.extend(float(a["held_prediction_mse"]) - float(b["held_prediction_mse"]) for a, b in paired
                              if a["held_prediction_mse"] and b["held_prediction_mse"])
            wins = sum(value > 1e-12 for value in deltas)
            losses = sum(value < -1e-12 for value in deltas)
            decided = wins + losses
            probability = sum(comb(decided, hits) for hits in range(wins, decided + 1)) / 2 ** decided
            lift = mean(deltas)
            yield dict(family=family, control=control, draws=len(deltas), wins=wins, losses=losses, p=probability,
                       released_lift=lift, mean_held_mse_delta=mean(errors) if errors else None,
                       lift_gate=lift >= MIN_LIFT and probability <= tail)


def summarize(source, output):
    indexed = {}
    for path in source.rglob("draws.csv"):
        with path.open(newline="") as item:
            rows = list(DictReader(item))
        keys = [(row["family"], row["regime"], int(row["draw"]), row["arm"]) for row in rows]
        if len(set(keys)) != len(keys) or set(indexed).intersection(keys):
            raise ValueError("duplicate chronological readout assessments")
        indexed.update(zip(keys, rows, strict=True))
    identities = {(family, regime, draw, arm) for family in WITNESSES for regime in REGIMES
                  for draw in DRAWS for arm in ARMS}
    if indexed.keys() != identities:
        raise ValueError("chronological readout summary requires all registered assessments")
    cells = []
    for family in WITNESSES:
        for regime in REGIMES:
            current = [indexed[family, regime, draw, "current_readout"] for draw in DRAWS]
            for arm in ARMS:
                rows = [indexed[family, regime, draw, arm] for draw in DRAWS]
                values = {field: [float(row[field]) for row in rows if row[field] != ""] for field in
                          ("fit_rows", "probe_gain", "held_prediction_mse", "held_supported", "value", "released", "commands")}
                delta = [float(row["released"]) - float(peer["released"]) for row, peer in zip(rows, current, strict=True)]
                cells.append(dict(family=family, regime=regime, arm=arm, draws=len(rows),
                                  approved=sum(row["approved"] == "True" for row in rows),
                                  assessment_losses=sum(int(row["assessment_losses"]) for row in rows),
                                  release_delta=mean(delta), release_wins=sum(change > 0 for change in delta),
                                  **{field: mean(numbers) if numbers else None for field, numbers in values.items()}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_csv(output / "paired-lift.csv", list(matched_lift(indexed)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    one = subparsers.add_parser("generate")
    one.add_argument("--family", choices=WITNESSES, required=True)
    one.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    one.add_argument("--output", type=Path, required=True)
    all_draws = subparsers.add_parser("summarize")
    all_draws.add_argument("--source", type=Path, required=True)
    all_draws.add_argument("--output", type=Path, required=True)
    settings = vars(parser.parse_args())
    operation = generate if settings.pop("command") == "generate" else summarize
    operation(**settings)
