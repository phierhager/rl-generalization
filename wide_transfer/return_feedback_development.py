"""Compare direct return prediction with fitted continuation values from the same log."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Representation
from wide_transfer.core import episode, select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.envelope_panel import EnvelopeEpisodes
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.inventory_panel import FAMILY as INVENTORY, InventoryEpisodes
from wide_transfer.program_bank_development import checked
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.structured_decisions import build_bank
from wide_transfer.structured_panel import StructuredEpisodes
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_replanning import verify_replanning


WORLDS = {INVENTORY: InventoryEpisodes, "ball_in_cup": EnvelopeEpisodes, "reacher": StructuredEpisodes}
ARMS = ("existing_bank", "observed_return", "fitted_continuation", "pessimistic_continuation")
REGIMES = ("stationary", "dynamics", "observation")
DRAWS = range(900380, 900386)
SHARDS = 3
RESETS = 32
BLOCK = 4
ITERATIONS = 6
RIDGE = 4.0
MIN_EPISODES = 3
LEVERAGE_PENALTY = 0.05


def features(observation, remaining, horizon, size):
    age = 1 - remaining / horizon
    signs = np.asarray([1.0 if int(observation) & (1 << position) else -1.0 for position in range(size)])
    return np.r_[1.0, age, age * age, signs, signs * age]


def dataset(trials, interface, actions):
    horizon, size, floor = interface.horizon, interface.features, interface.fixed_retreat
    indexed = {action: index for index, action in enumerate(actions)}
    current, future, commands, done, returns, groups = [], [], [], [], [], []
    for number, trace in enumerate(trials):
        moves = trace.trace
        if not moves or (not moves[-1][2].done and moves[-1][0] > 1):
            continue
        source = trace.observation
        total = (max(trace.returned, floor) - floor) / (1 - floor)
        if moves[-1][0] == 1:
            total = 0.0
        for step, (remaining, action, outcome) in enumerate(moves):
            if action in indexed and remaining > 1:
                terminal = step + BLOCK >= len(moves) or remaining <= BLOCK + 1
                encoded = features(source, remaining, horizon, size)
                following = encoded
                if not terminal:
                    next_token = moves[step + BLOCK - 1][2].observation
                    following = features(next_token, remaining - BLOCK, horizon, size)
                current.append(encoded)
                future.append(following)
                commands.append(indexed[action])
                done.append(terminal)
                returns.append(total)
                groups.append(number)
            source = outcome.observation
    return tuple(np.asarray(column) for column in (current, future, commands, done, returns, groups))


class ReturnFit:
    def __init__(self, rows, action_count):
        basis, _, actions, _, _, groups = rows
        width = basis.shape[1]
        self.packs = {}
        self.limits = np.full((2, action_count), -1.0)
        self.covariance = np.zeros((2, action_count, width, width))
        self.coefficients = np.zeros((2, action_count, width))
        for fold in range(2):
            for action in range(action_count):
                matching = np.flatnonzero((groups % 2 == fold) & (actions == action))
                if len(set(groups[matching])) < MIN_EPISODES:
                    continue
                design = basis[matching]
                gram = design.T @ design + RIDGE * np.eye(width)
                inverse = np.linalg.solve(gram, np.eye(width))
                leverage = self.leverage(design, inverse[None, None, :, :]).ravel()
                self.limits[fold, action] = 1.20 * np.quantile(leverage, .95)
                self.covariance[fold, action] = inverse
                self.packs[fold, action] = matching, inverse @ design.T

    @staticmethod
    def leverage(basis, covariance):
        quadratic = np.einsum("bi,faij,bj->bfa", basis, covariance, basis, optimize=True)
        return np.sqrt(np.maximum(0.0, quadratic))

    def regress(self, targets):
        for pair, (subset, estimate) in self.packs.items():
            self.coefficients[pair] = estimate @ targets[subset]

    def support(self, basis):
        leverage = self.leverage(basis, self.covariance)
        valid = (leverage <= self.limits).all(axis=1)
        return valid, LEVERAGE_PENALTY * leverage.max(axis=1)

    def scores(self, basis, support, pessimistic, coefficients=None):
        valid, penalty = support
        weights = self.coefficients if coefficients is None else coefficients
        estimates = np.einsum("bi,fai->bfa", basis, weights)
        points = estimates.min(axis=1) - penalty if pessimistic else estimates.mean(axis=1)
        values = np.clip(points, 0.0, 1.0)
        return np.where(valid, values, 0.0)


class ReturnPolicy:
    representation = Representation()

    def __init__(self, model, interface, actions, weights, pessimistic=False):
        self.model, self.interface, self.actions, self.weights = model, interface, actions, weights
        self.pessimistic = pessimistic
        self.fallback, self.guards, self.table = interface.fallback, {}, {}

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1 or self.model is None:
            return self.fallback
        row = features(context[0], remaining, self.interface.horizon, self.interface.features)[None, :]
        scores = self.model.scores(row, self.model.support(row), self.pessimistic, self.weights)[0]
        best = int(scores.argmax())
        return self.actions[best] if scores[best] > 0 else self.fallback


def fit_returns(rows, action_count):
    _, next_values, _, terminal, observed, _ = rows
    if not len(observed) or not np.any(observed > 0):
        return None, None, None, None
    model = ReturnFit(rows, action_count)
    model.regress(observed)
    direct = model.coefficients.copy()
    support = model.support(next_values)
    fitted = []
    for pessimistic in (False, True):
        model.coefficients[:] = direct
        for _ in range(ITERATIONS):
            continuation = model.scores(next_values, support, pessimistic).max(axis=1)
            model.regress(np.where(terminal, observed, continuation))
        fitted.append(model.coefficients.copy())
    return model, direct, *fitted


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"return-feedback:{family}:{draw}"
    training = make(family, mode, 0, f"training:{seed}")
    try:
        interface = training.interface
        floor, horizon = interface.fixed_retreat, interface.horizon
        if not interface.features or not interface.can_preserve_retreat:
            raise ValueError("this comparison requires a protected numerical observation interface")
        protected = CheckedTrials(training)
        fit = ReplanningFit(interface, f"learner:{seed}", floor, previous={}, archives={})
        fit.advance(protected, BUDGET.fit, BUDGET.fit)
        if training.blocked or training.spent > BUDGET.fit:
            raise ValueError("the common logged exploration exceeded its budget")
        actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback}))
        rows = dataset(fit.trials, interface, actions)
        model, direct, updated, conservative = fit_returns(rows, len(actions))
        bank = build_bank(fit)
    finally:
        training.close()
    screening = make(family, mode, 0, f"screening:{seed}")
    try:
        selected, _ = select(CheckedTrials(screening), bank, BUDGET.screen)
    finally:
        screening.close()
    proposals = (bank[selected], DeadlineController(ReturnPolicy(model, interface, actions, direct)),
                 DeadlineController(ReturnPolicy(model, interface, actions, updated)),
                 DeadlineController(ReturnPolicy(model, interface, actions, conservative, pessimistic=True)))
    for arm, proposal in zip(ARMS, proposals, strict=True):
        audit = make(family, mode, 0, f"audit:{seed}")
        try:
            approved = checked(audit, proposal)
        finally:
            audit.close()
        scoring = make(family, mode, 0, f"scoring:{seed}")
        try:
            protected = CheckedTrials(scoring)
            outcomes = [episode(protected, protected.spent + horizon + 1, proposal) for _ in range(RESETS)]
            value = mean(trace.returned for trace in outcomes)
            actions_taken = mean(sum(action != interface.fallback for _, action, _ in trace.trace) for trace in outcomes)
            starts_supported = 0.0
            if model is not None:
                starts = np.asarray([features(t.observation, horizon, horizon, interface.features) for t in outcomes])
                valid, _ = model.support(starts)
                starts_supported = float(valid.any(axis=1).mean())
        finally:
            scoring.close()
        yield dict(family=family, regime=mode, draw=draw, arm=arm, interactions=training.spent, records=len(rows[0]),
                   positive_episodes=sum(t.returned > floor for t in fit.trials), nonretreat_actions=actions_taken,
                   valid_start_fraction=starts_supported, value=value, approved=approved, released=value if approved else floor)


def study(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), approved=sum(r["approved"] for r in group),
                              **{field: mean(row[field] for row in group) for field in
                                 ("records", "positive_episodes", "valid_start_fraction", "nonretreat_actions", "value", "released")}))
    write_csv(output / "return-feedback.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
