"""Separate persistent drift from reset-dependent actuation before planning."""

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
from wide_transfer.episode_response_development import FAMILIES, NumericalEpisodes
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.typed_portfolio import PortfolioFit


DRAWS = range(880000, 880016)
ARMS = ("typed", "pooled_drift", "local_drift", "checked_drift")
BLOCK, BEAM = 4, 5


def ridge(x, y, penalty):
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)


class DynamicsFit:
    def __init__(self, examples, actions):
        observations = np.stack([start for start, _, _, _, _ in examples])
        low, self.center, high = np.quantile(observations, (0.1, 0.5, 0.9), axis=0)
        self.scale = np.maximum(high - low, 0.025)
        self.low = self.encode(observations.min(axis=0)) - 0.1
        self.high = self.encode(observations.max(axis=0)) + 0.1
        self.design = np.column_stack((np.ones(len(actions)), actions))
        before, changes = [], []
        groups, goals = defaultdict(list), []
        for start, action, end, success, trial in examples:
            groups[trial, action].append(len(before))
            before.append(self.encode(start))
            changes.append((end - start) / self.scale)
            if success:
                goals.append(self.encode(end))
        before, changes = np.asarray(before), np.asarray(changes)
        centered_state, centered_delta = before.copy(), changes.copy()
        for positions in groups.values():
            centered_state[positions] -= before[positions].mean(axis=0)
            centered_delta[positions] -= changes[positions].mean(axis=0)
        self.drift = ridge(centered_state, centered_delta, 1.0)
        residual = changes - before @ self.drift
        self.pooled = ridge(self.design[[row[1] for row in examples]], residual, 0.5)
        variation = np.square(residual).mean(axis=1)
        self.threshold = max(0.06, 3 * float(np.sqrt(np.median(variation))))
        self.goal = np.mean(goals, axis=0) if goals else None
        if goals:
            centered = np.asarray(goals) - self.goal
            covariance = centered.T @ centered / len(goals)
            self.weight = np.linalg.inv(0.04 * np.eye(len(self.goal)) + covariance)

    def encode(self, observation):
        return (observation - self.center) / self.scale

    def plan(self, state, coefficients, remaining):
        drift = self.drift + np.eye(len(state))
        effects = self.design @ coefficients
        states, first = state[None, :], np.zeros(1, dtype=int)
        best, action = np.inf, 0
        for depth in range(3):
            steps = min(BLOCK, remaining - 1 - depth * BLOCK)
            if steps <= 0:
                break
            expansion = np.repeat(states, len(effects), axis=0)
            offset = np.tile(effects, (len(states), 1))
            choices = np.tile(np.arange(len(effects)), len(states)) if depth == 0 else np.repeat(first, len(effects))
            distance = np.full(len(expansion), np.inf)
            for step in range(steps):
                expansion = np.clip(expansion @ drift + offset, self.low, self.high)
                relative = expansion - self.goal
                squared = np.einsum("ni,ij,nj->n", relative, self.weight, relative)
                distance = np.minimum(distance, squared + 0.005 * (depth * BLOCK + step))
            keep = np.argsort(distance, kind="stable")[:BEAM]
            states, first = expansion[keep], choices[keep]
            if distance[keep[0]] < best:
                best, action = distance[keep[0]], first[0]
        return int(action)


class LocalController:
    representation = Representation()

    def __init__(self, world, fit, mode):
        self.world, self.fit, self.mode = world, fit, mode
        self.fallback = world.interface.fallback
        self.guards, self.table = {}, {}
        self.probes = (0, *(action for pair in world.interface.feedback_pairs for action in pair), 0)

    def action(self, context, remaining, abort=False):
        if abort or remaining == 1 or self.fit.goal is None:
            return self.fallback
        state = self.fit.encode(self.world.current)
        if remaining == self.world.interface.horizon:
            self.previous = self.last_action = None
            self.errors = self.left = self.seen = 0
            self.pending = list(self.probes) if self.mode != "pooled_drift" else []
            self.local = self.fit.pooled
            self.precision = 0.2 * np.eye(self.fit.design.shape[1])
            self.response = self.precision @ self.local
        if self.previous is not None and self.mode != "pooled_drift":
            direction = self.fit.design[self.last_action]
            observed = state - self.previous - self.previous @ self.fit.drift
            discrepancy = np.sqrt(np.mean(np.square(observed - direction @ self.local)))
            if not self.pending and self.seen >= 2 * len(self.probes):
                self.errors = self.errors + 1 if discrepancy > self.fit.threshold else 0
            self.precision += np.outer(direction, direction)
            self.response += np.outer(direction, observed)
            self.local = np.linalg.solve(self.precision, self.response)
            self.seen += 1
        self.previous = state
        if self.mode == "checked_drift" and self.errors >= 2:
            return self.fallback
        if self.left:
            self.left -= 1
        elif self.pending:
            self.last_action, self.left = self.pending.pop(0), 1
        else:
            self.last_action = self.fit.plan(state, self.local, remaining)
            self.left = BLOCK - 1
        return self.last_action


def case(family, draw):
    seed = f"local-drift:{family}:{draw}"
    world = NumericalEpisodes(family, f"training:{seed}", capture=True)
    reference = Controller(Representation(), world.interface.fallback)
    try:
        baseline = episode(world, 2, reference).returned
        fit = PortfolioFit(world.interface, seed, baseline)
        fit.advance(world, BUDGET.fit, effort=BUDGET.fit - world.spent)
        typed = {name: DeadlineController(policy) for name, policy in fit.bank().items()}
        rows = []
        for trial in fit.trials:
            readouts = world.logs[trial.start]
            for index, (_, action, outcome) in enumerate(trial.trace):
                if action != world.interface.fallback:
                    rows.append((readouts[index], action, readouts[index + 1], outcome.reward > baseline, trial.start))
        dynamics = DynamicsFit(rows, np.asarray(world.world.task.actions))
    finally:
        world.close()
    for arm in ARMS:
        checking = NumericalEpisodes(family, f"checking:{seed}")
        try:
            if arm == "typed":
                name, _ = select(checking, typed, BUDGET.screen)
                candidate = typed[name]
            else:
                candidate = DeadlineController(LocalController(checking, dynamics, arm))
            proof = normalized_audit(checking, candidate, reference, 4096, 1, 0.0)
        finally:
            checking.close()
        evaluation = NumericalEpisodes(family, f"evaluation:{seed}")
        try:
            if arm != "typed":
                candidate = DeadlineController(LocalController(evaluation, dynamics, arm))
            horizon = evaluation.interface.horizon
            observed = mean(episode(evaluation, evaluation.spent + horizon + 1, candidate).returned for _ in range(32))
        finally:
            evaluation.close()
        approved = proof["reason"] == "gain"
        yield dict(draw=draw, family=family, arm=arm, discovery=dynamics.goal is not None, approved=approved,
                   value=observed, gain=(observed - baseline) / (1 - baseline) if approved else 0.0)


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::2] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        summary.append(dict(family=family, arm=arm, draws=len(group), discovery=sum(r["discovery"] for r in group),
                            approved=sum(r["approved"] for r in group), value=mean(r["value"] for r in group),
                            gain=mean(r["gain"] for r in group)))
    write_csv(output / "local-dynamics.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
