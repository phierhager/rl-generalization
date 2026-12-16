"""Compare full observation support with support in learned action-value directions."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.core import select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.public_readout_development import Bins, PublicVector, assess, collect, encode_trials, expose_public
from wide_transfer.return_feedback_development import REGIMES, WORLDS, ReturnFit, ReturnPolicy, dataset, features, fit_returns
from wide_transfer.structured_decisions import build_bank
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_replanning import verify_replanning


ARMS = ("existing_bank", "full_readout", "variance_projection", "action_value_projection")
DRAWS = range(900500, 900506)
SHARDS = 3
CLOCK_FEATURES = 3
MAX_DIRECTIONS = 6


class ProjectionPolicy(ReturnPolicy):
    def __init__(self, model, interface, actions, weights, encoding, projection):
        super().__init__(model, interface, actions, weights)
        self.encoding, self.projection = encoding, projection

    def basis(self, observations, remaining):
        encoded = [features(self.encoding.token(obs), remaining, self.interface.horizon, self.encoding.width) for obs in observations]
        return np.asarray(encoded) @ self.projection

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1 or self.model is None:
            return self.fallback
        sample = self.basis((context[0],), remaining)
        scores = self.model.scores(sample, self.model.support(sample), False, self.weights)[0]
        best = int(scores.argmax())
        return self.actions[best] if scores[best] > 0 else self.fallback


def isolate(rows, select):
    return tuple(column[select] for column in rows)


def split(rows):
    if not len(rows[0]):
        return rows, rows
    episodes = rows[-1]
    return isolate(rows, episodes % 3 == 0), isolate(rows, episodes % 3 != 0)


def covariance_of_contrasts(discovery, actions):
    basis, _, _, _, success, _ = discovery
    width = basis.shape[1] - CLOCK_FEATURES
    if not np.any(success > 0):
        return np.zeros((width, width))
    initial = ReturnFit(discovery, len(actions))
    initial.regress(success)
    used = (initial.limits >= 0).all(axis=0)
    if used.sum() < 2:
        return np.zeros((width, width))
    weights = initial.coefficients[:, used, CLOCK_FEATURES:]
    centered = weights - weights.mean(axis=1, keepdims=True)
    product = centered[0].T @ centered[1]
    return (product + product.T) / 2


def orthonormal(matrix):
    scores, vectors = np.linalg.eigh(matrix)
    return scores[::-1], vectors[:, ::-1]


def unique_boundary(scores, rank):
    tolerance = 1e-9 * max(1.0, abs(scores[0]))
    return scores[rank - 1] > tolerance and (rank == len(scores) or scores[rank - 1] > scores[rank] + tolerance)


def shared_projections(discovery, actions, width):
    clock = np.eye(width)[:, :CLOCK_FEATURES]
    if not len(discovery[0]):
        return 0, clock, clock
    values = discovery[0][:, CLOCK_FEATURES:]
    centered = values - values.mean(axis=0)
    variance, observed = orthonormal(centered.T @ centered / len(centered))
    contrasts, directional = orthonormal(covariance_of_contrasts(discovery, actions))
    usable = [rank for rank in range(1, min(MAX_DIRECTIONS, len(variance)) + 1)
              if unique_boundary(variance, rank) and unique_boundary(contrasts, rank)]
    rank = max(usable, default=0)

    def assemble(directions):
        values = np.pad(directions[:, :rank], ((CLOCK_FEATURES, 0), (0, 0)))
        return np.column_stack((clock, values))

    return rank, assemble(observed), assemble(directional)


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"decision-support:{family}:{draw}"
    fit, interface, spent = collect(make, family, mode, seed)
    floor, horizon = interface.fixed_retreat, interface.horizon
    actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback}))
    vectors = [token.public for number, trial in enumerate(fit.trials) if number % 3 == 0
               for token in (trial.observation, *(result.observation for _, _, result in trial.trace)) if isinstance(token, PublicVector)]
    encoding = Bins(np.asarray(vectors), (0.25, 0.50, 0.75))
    encoded = replace(interface, features=encoding.width)
    rows = dataset(encode_trials(fit.trials, encoding), encoded, actions)
    discovery, estimation = split(rows)
    width = CLOCK_FEATURES + 2 * encoding.width
    rank, observed, directional = shared_projections(discovery, actions, width)
    screen = expose_public(make(family, mode, 0, f"screening:{seed}"))
    try:
        bank = build_bank(fit)
        selected, _ = select(CheckedTrials(screen), bank, BUDGET.screen)
    finally:
        screen.close()
    proposals = [bank[selected]]
    for projection in (np.eye(width), observed, directional):
        before, after, *suffix = estimation
        projected = (before @ projection, after @ projection, *suffix) if len(before) else estimation
        model, _, weights, _ = fit_returns(projected, len(actions))
        proposals.append(DeadlineController(ProjectionPolicy(model, interface, actions, weights, encoding, projection)))

    for arm, policy in zip(ARMS, proposals, strict=True):
        value, action_count, approved, outcomes = assess(make, family, mode, seed, policy)
        support, dimension = None, None
        if isinstance(policy.base, ProjectionPolicy):
            base = policy.base
            dimension = base.projection.shape[1]
            support = 0.0
            if base.model is not None:
                starts = base.basis([row.observation for row in outcomes], horizon)
                valid, _ = base.model.support(starts)
                support = float(valid.any(axis=1).mean())
        yield dict(family=family, regime=mode, draw=draw, arm=arm, fit_interactions=spent,
                   projection_rank=rank, dimension=dimension, supported_starts=support, nonretreat_actions=action_count,
                   discovery_rewards=sum(t.returned > floor for number, t in enumerate(fit.trials) if number % 3 == 0),
                   value=value, approved=approved, released=value if approved else floor)


def study(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
            optional = {field: [r[field] for r in group if r[field] is not None] for field in ("dimension", "supported_starts")}
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group), approved=sum(r["approved"] for r in group),
                              **{field: mean(values) if values else None for field, values in optional.items()},
                              **{field: mean(row[field] for row in group) for field in
                                 ("projection_rank", "discovery_rewards", "nonretreat_actions", "value", "released")}))
    write_csv(output / "directional-support.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
