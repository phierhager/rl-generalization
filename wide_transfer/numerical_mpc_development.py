"""Compare short model-predictive proposals from protected numerical trajectories."""

import argparse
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
from wide_transfer.transport_development import open_world
from wide_transfer.typed_portfolio import PortfolioFit


FAMILIES = ("ball_in_cup", "pendulum")
ARMS = ("typed", "nominal", "disagreement")
DRAWS = range(800000, 800016)
BEAM_WIDTH, PLANNING_DEPTH, REPEAT = 6, 8, 3


class NumericalReadouts:
    def __init__(self, family, seed, capture=False):
        if family == "pendulum":
            self.world = open_world(family, "stationary", 0, seed)
            reader = "observe"
        else:
            self.world = EnvelopeEpisodes(family, "stationary", 0, seed)
            reader = "read"
        self.capture = capture
        self.logs = {}
        self.interface = self.world.interface
        read = getattr(self.world.task, reader)

        def capture_readout(observation, regime, active):
            values = observation.values() if isinstance(observation, dict) else (observation,)
            self.current = np.concatenate([np.asarray(value).ravel() for value in values])
            if self.capture:
                self.trace.append(self.current)
            return read(observation, regime, active)

        setattr(self.world.task, reader, capture_readout)

    @property
    def spent(self):
        return self.world.spent

    def reset(self):
        if self.capture:
            self.trace = self.logs[self.spent] = []
        return self.world.reset()

    def step(self, action):
        return self.world.step(action)

    def truncate(self):
        self.world.truncate()

    def close(self):
        self.world.close()


def examples(trials, world):
    rows = []
    for index, trial in enumerate(trials):
        observed = world.logs[trial.start]
        for position, (_, action, outcome) in enumerate(trial.trace):
            if action != world.interface.fallback:
                rows.append((observed[position], action, observed[position + 1], outcome.reward > 0, index % 2))
    return rows


def regress(design, value, weights, regularization):
    weighted = design * weights[:, None]
    ridge = regularization * np.eye(design.shape[1])
    return np.linalg.solve(design.T @ weighted + ridge, weighted.T @ value)


class NumericModel:
    def __init__(self, data):
        current, action, successor, success, split = (np.asarray(column) for column in zip(*data, strict=True))
        quantile = np.quantile(current, (0.10, 0.50, 0.90), axis=0)
        self.center = quantile[1]
        self.scale = np.maximum(quantile[2] - quantile[0], 0.025)
        current, successor = self.encode(current), self.encode(successor)
        self.low = np.minimum(current.min(axis=0), successor.min(axis=0)) - 0.1
        self.high = np.maximum(current.max(axis=0), successor.max(axis=0)) + 0.1
        self.actions = tuple(sorted(set(action)))
        self.pairs = np.triu_indices(current.shape[1])
        design = self.linear(current)
        dy = successor - current
        prototypes = []
        for member in (0, 1):
            chosen = split == member
            shared = regress(design[chosen], dy[chosen], np.ones(chosen.sum()), 1.0)
            residual = dy - design @ shared
            curves = []
            for value in self.actions:
                supported = chosen & (action == value)
                corrections = regress(design[supported], residual[supported], np.ones(supported.sum()), 2.0)
                curves.append(shared + corrections)
            prototypes.append(curves)
        self.dynamics = np.asarray(prototypes)
        weighted = np.where(success, 0.5 / max(1, success.sum()), 0.5 / max(1, (~success).sum()))
        self.goal = regress(self.quadratic(successor), 2 * success - 1, weighted, 0.03)

    def encode(self, observations):
        return (observations - self.center) / self.scale

    def linear(self, states):
        return np.concatenate((np.ones(states.shape[:-1] + (1,)), states), axis=-1)

    def quadratic(self, states):
        a, b = self.pairs
        return np.concatenate((self.linear(states), states[..., a] * states[..., b]), axis=-1)

    def plan(self, observation, remaining, conservative):
        state = self.encode(observation)
        states = np.broadcast_to(state, (2, 1, len(state)))
        paths = np.empty((1, 0), dtype=np.int64)
        n = len(self.actions)
        best_path, best_score = (), -float("inf")
        for depth in range(min(PLANNING_DEPTH, (remaining - 1 + REPEAT - 1) // REPEAT)):
            indices = np.tile(np.arange(n), paths.shape[0])
            next_states = np.repeat(states, n, axis=1)
            expansion = np.column_stack((np.repeat(paths, n, axis=0), indices))
            for _ in range(min(REPEAT, remaining - 1 - depth * REPEAT)):
                change = np.einsum("mci,mcij->mcj", self.linear(next_states), self.dynamics[:, indices])
                next_states = np.clip(next_states + change, self.low, self.high)
            scores = self.quadratic(next_states) @ self.goal
            if conservative:
                discrepancy = np.sqrt(np.mean((next_states[0] - next_states[1]) ** 2, axis=1))
                ranking = scores.min(axis=0) - 0.25 * discrepancy
            else:
                ranking = scores.mean(axis=0)
            choice = np.argsort(ranking, kind="stable")[-BEAM_WIDTH:]
            states, paths = next_states[:, choice], expansion[choice]
            if ranking[choice[-1]] > best_score:
                best_path, best_score = paths[-1], ranking[choice[-1]]
        return [self.actions[i] for i in best_path for _ in range(REPEAT)]


class ModelController:
    representation = Representation()

    def __init__(self, world, model, conservative):
        self.world, self.model, self.conservative = world, model, conservative
        self.fallback = world.interface.fallback
        self.guards, self.table, self.moves = {}, {}, []

    def action(self, context, remaining, abort=False):
        if abort or remaining == 1:
            return self.fallback
        if not self.moves or remaining == self.world.interface.horizon:
            self.moves = self.model.plan(self.world.current, remaining, self.conservative)[:REPEAT]
        return self.moves.pop(0)


def case(family, draw):
    seed = f"numeric-mpc:{family}:{draw}"
    exploration = NumericalReadouts(family, f"training:{seed}", capture=True)
    reference = Controller(Representation(), exploration.interface.fallback)
    try:
        baseline = episode(exploration, 2, reference).returned
        fit = PortfolioFit(exploration.interface, seed, baseline)
        fit.advance(exploration, BUDGET.fit, effort=BUDGET.fit - exploration.spent)
        data = examples(fit.trials, exploration)
        model = NumericModel(data) if any(row[3] for row in data) else None
        bank = {name: DeadlineController(policy) for name, policy in fit.bank().items()}
    finally:
        exploration.close()
    for arm in ARMS:
        checking = NumericalReadouts(family, f"checking:{seed}")
        try:
            if arm == "typed":
                name, _ = select(checking, bank, BUDGET.screen)
                candidate = bank[name]
            else:
                candidate = DeadlineController(ModelController(checking, model, arm == "disagreement")) if model else reference
            proof = normalized_audit(checking, candidate, reference, 4096, 1, 0.0)
        finally:
            checking.close()
        validation = NumericalReadouts(family, f"validation:{seed}")
        try:
            if arm != "typed" and model:
                candidate = DeadlineController(ModelController(validation, model, arm == "disagreement"))
            horizon = validation.interface.horizon
            value = mean(episode(validation, validation.spent + horizon + 1, candidate).returned for _ in range(24))
        finally:
            validation.close()
        approved = proof["reason"] == "gain"
        yield dict(family=family, draw=draw, arm=arm, approved=approved, discovered=model is not None, value=value,
                   gain=(value - baseline) / (1 - baseline) if approved else 0.0)


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::4] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        summary.append(dict(family=family, arm=arm, draws=len(group), discovery=sum(r["discovered"] for r in group),
                            approved=sum(r["approved"] for r in group), value=mean(r["value"] for r in group),
                            gain=mean(r["gain"] for r in group)))
    write_csv(output / "numerical-mpc.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
