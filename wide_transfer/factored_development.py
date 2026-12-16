"""Compare compositional proposals trained on the same protected episodes."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.core import episode, select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.envelope_panel import EnvelopeEpisodes
from wide_transfer.evidence_budget import BUDGET, audit
from wide_transfer.typed_portfolio import PortfolioFit


FAMILIES = ("ball_in_cup", "doorkey")
ARMS = ("typed", "whole_observation", "factored")
DRAWS = range(760000, 760016)
BACKUP_DRAWS = range(760016, 760032)
BACKUPS = {"one_backup": 1, "eight_backups": 8}


@dataclass(frozen=True)
class Example:
    observation: tuple
    action: int
    returned: float
    weight: float
    successor: tuple | None
    reward: float


class Readouts(EnvelopeEpisodes):
    def __init__(self, family, seed, capture=False):
        super().__init__(family, "stationary", 0, seed)
        self.capture = capture
        self.logs = {}
        read = self.task.read

        def capture_readout(observation, regime, active):
            token = read(observation, regime, active)
            if self.interface.features:
                values = np.concatenate([np.asarray(value).ravel() for value in observation.values()])
            else:
                values = np.append(observation["image"].ravel(), observation["direction"])
            self.current = (token, values)
            if self.capture:
                self.trace.append(self.current)
            return token

        self.task.read = capture_readout

    def reset(self):
        if self.capture:
            self.trace = self.logs[self.spent] = []
        return super().reset()


def examples(trials, world):
    result = []
    for trial in trials:
        if not trial.trace or not trial.trace[-1][2].done:
            continue
        weight = len(trial.trace) ** -0.5
        readouts = world.logs[trial.start]
        aligned = readouts[:len(trial.trace)]
        for index, ((remaining, action, outcome), (token, values)) in enumerate(zip(trial.trace, aligned, strict=True)):
            if action != world.interface.fallback:
                successor = (*readouts[index + 1], remaining - 1) if not outcome.done and remaining > 1 else None
                result.append(Example((token, values, remaining), action, trial.returned, weight, successor, outcome.reward))
    return result


class ObservationBasis:
    def __init__(self, factored, numeric, horizon, data):
        self.factored = factored
        self.horizon = horizon
        self.indices = {}
        self.edges = np.quantile([row.observation[1] for row in data], (0.2, 0.4, 0.6, 0.8), axis=0) if factored and numeric else None

    def features(self, token, values, remaining):
        yield ("offset",)
        yield ("time", min(3, 4 * (remaining - 1) // self.horizon))
        if not self.factored:
            yield ("observation", token)
            return
        factors = np.sum(values[None, :] > self.edges, axis=0) if self.edges is not None else values
        for position, value in enumerate(factors):
            yield "field", position, int(value)
        for position, (left, right) in enumerate(zip(factors, factors[1:])):
            yield "adjacent", position, int(left), int(right)

    def matrix(self, observations, fit=False):
        rows, columns = [], []
        for index, observation in enumerate(observations):
            if fit:
                for key in self.features(*observation):
                    self.indices.setdefault(key, len(self.indices))
            active = self.active(*observation)
            rows.extend([index] * len(active))
            columns.extend(active)
        return csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(observations), len(self.indices)))

    def active(self, token, values, remaining):
        return [self.indices[key] for key in self.features(token, values, remaining) if key in self.indices]


def fit_value(data, interface, factored, backups=0):
    basis = ObservationBasis(factored, bool(interface.features), interface.horizon, data)
    matrix = basis.matrix([row.observation for row in data], fit=True)
    executed = np.asarray([row.action for row in data])
    returns = np.asarray([row.returned for row in data])
    weights = np.asarray([row.weight for row in data])
    actions = tuple(sorted(set(executed)))
    reference = interface.fixed_retreat
    by_action = []
    for action in actions:
        selected = np.flatnonzero(executed == action)
        by_action.append((selected, matrix[selected].multiply(weights[selected, None])))

    def fit(targets):
        slopes = [lsqr(design, (targets[indices] - reference) * weights[indices], damp=0.5, iter_lim=80)[0]
                  for indices, design in by_action]
        return np.asarray(slopes).T

    coefficients = fit(returns)
    if backups:
        support = defaultdict(set)
        for row in data:
            support[row.observation[0]].add(row.action)
        continuing = [index for index, row in enumerate(data) if row.successor is not None]
        next_observations = [data[index].successor for index in continuing]
        next_matrix = basis.matrix(next_observations)
        allowed = np.asarray([[action in support[row[0]] for action in actions] for row in next_observations], dtype=bool)
        rewards = np.asarray([row.reward for row in data], dtype=float)
        for _ in range(backups):
            target = rewards.copy()
            if continuing:
                estimate = np.where(allowed, next_matrix @ coefficients + reference, reference)
                target[continuing] = np.clip(rewards[continuing] + np.maximum(reference, estimate.max(axis=1)), 0, 1)
            coefficients = fit((returns + target) / 2)
    return basis, actions, coefficients


class ReturnPolicy:
    representation = Representation()

    def __init__(self, world, value_model):
        self.world = world
        self.basis, self.actions, self.coefficients = value_model
        self.fallback = world.interface.fallback
        self.guards, self.table = {}, {}

    def action(self, context, remaining, abort=False):
        if abort or remaining == 1:
            return self.fallback
        token, values = self.world.current
        active = self.basis.active(token, values, remaining)
        return self.actions[int(self.coefficients[active].sum(axis=0).argmax())]


def case(family, draw, backups):
    seed = f"factored:{family}:{draw}"
    training = Readouts(family, f"training:{seed}", capture=True)
    reference = Controller(Representation(), training.interface.fallback)
    try:
        baseline = episode(training, 2, reference).returned
        model = PortfolioFit(training.interface, seed, baseline)
        model.advance(training, BUDGET.fit, effort=BUDGET.fit - training.spent)
        data = examples(model.trials, training)
        arms = (*ARMS, *BACKUPS) if backups else ARMS
        values = {arm: fit_value(data, training.interface, arm != "whole_observation", BACKUPS.get(arm, 0))
                  for arm in arms[1:]} if data else {}
        typed = {name: DeadlineController(policy) for name, policy in model.bank().items()}
        successes = sum(trial.returned > baseline for trial in model.trials)
        training_cost = training.spent
    finally:
        training.close()

    for arm in arms:
        checking = Readouts(family, f"checking:{seed}")
        try:
            key, certified = None, False
            candidates = typed if arm == "typed" else {arm: ReturnPolicy(checking, values[arm])} if arm in values else {}
            if candidates:
                key, _ = select(checking, candidates, BUDGET.screen)
                proof = audit(checking, candidates[key], reference, BUDGET.initial - training_cost, BUDGET.reference_trials, 1)
                certified = proof["bound"] > 0
        finally:
            checking.close()
        evaluation = Readouts(family, f"evaluation:{seed}")
        try:
            if key is None:
                value = baseline
            else:
                candidate = typed[key] if arm == "typed" else ReturnPolicy(evaluation, values[arm])
                horizon = evaluation.interface.horizon
                value = mean(episode(evaluation, evaluation.spent + horizon + 1, candidate).returned for _ in range(32))
        finally:
            evaluation.close()
        yield dict(family=family, draw=draw, arm=arm, training_successes=successes, certified=certified,
                   value=value, gain=(value - baseline) / (1 - baseline) if certified else 0.0)


def develop(family, shard, output, backups):
    draws = BACKUP_DRAWS if backups else DRAWS
    rows = [row for draw in draws[shard::2] for row in case(family, draw, backups)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in (*ARMS, *BACKUPS) if backups else ARMS:
        group = [row for row in rows if row["arm"] == arm]
        summary.append(dict(family=family, arm=arm, draws=len(group), discovery=sum(r["training_successes"] > 0 for r in group),
                            approved=sum(r["certified"] for r in group), value=mean(r["value"] for r in group),
                            gain=mean(r["gain"] for r in group)))
    write_csv(output / "factored.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backups", action="store_true")
    args = parser.parse_args()
    develop(args.family, args.shard, args.output, args.backups)
