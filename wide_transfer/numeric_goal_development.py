"""Constrain numerical planning with repeatedly observed terminal directions."""

import argparse
from copy import copy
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
from wide_transfer.local_dynamics_development import DynamicsFit, LocalController
from wide_transfer.typed_portfolio import PortfolioFit


ARMS = ("typed", "pooled_full", "local_full", "pooled_subspace", "local_subspace")
DRAWS = range(885000, 885016)


def projected_metric(before, terminal, center):
    dim = before[0].shape[1]
    if min(map(len, terminal)) < 1:
        return None, 0
    effect = np.zeros((dim, dim))
    for training, validation in ((0, 1), (1, 0)):
        stationary = before[training] - before[training].mean(axis=0)
        whitened = stationary.T @ stationary / len(stationary) + 0.02 * np.eye(dim)
        values, basis = np.linalg.eigh(whitened)
        whitening = (basis / np.sqrt(values)) @ basis.T
        goals = terminal[training] - terminal[training].mean(axis=0)
        covariance = (goals @ whitening).T @ (goals @ whitening) / len(goals)
        _, axes = np.linalg.eigh(covariance)
        if len(goals) == 1:
            axes = np.eye(dim)
            whitening = np.eye(dim)
        for axis in (whitening @ axes).T:
            axis = axis / np.linalg.norm(axis)
            mean_goal = terminal[training].mean(axis=0)
            errors = []
            for fold in (training, validation):
                background = np.mean(((before[fold] - mean_goal) @ axis) ** 2)
                positive = np.mean(((terminal[fold] - mean_goal) @ axis) ** 2)
                errors.append((0.01 + positive) / (0.01 + background))
            if max(errors) < 0.35:
                effect += np.outer(axis, axis) * (1 - max(errors))
    eigenvalues, vectors = np.linalg.eigh(effect)
    selected = eigenvalues >= 0.50
    if not selected.any():
        return None, 0
    probes = vectors[:, selected]
    dispersion = (np.concatenate(terminal) - center) @ probes
    variation = np.mean(np.square(dispersion), axis=0)
    return (probes / (0.03 + variation)) @ probes.T, int(selected.sum())


def case(family, draw):
    seed = f"numeric-goal:{family}:{draw}"
    world = NumericalEpisodes(family, f"training:{seed}", capture=True)
    reference = Controller(Representation(), world.interface.fallback)
    try:
        baseline = episode(world, 2, reference).returned
        fitted = PortfolioFit(world.interface, seed, baseline)
        fitted.advance(world, BUDGET.fit, effort=BUDGET.fit - world.spent)
        typed = {name: DeadlineController(policy) for name, policy in fitted.bank().items()}
        examples, background, successes = [], [[], []], [[], []]
        for index, trial in enumerate(fitted.trials):
            readouts = world.logs[trial.start]
            for position, (_, action, outcome) in enumerate(trial.trace):
                if action == world.interface.fallback:
                    continue
                before, after = readouts[position:position + 2]
                successful = outcome.reward > baseline
                examples.append((before, action, after, successful, trial.start))
                (successes if successful else background)[index % 2].append(after)
        fit = DynamicsFit(examples, np.asarray(world.world.task.actions))
        projected = copy(fit)
        dimension = 0
        if fit.goal is not None and all(background) and all(successes):
            weights, dimension = projected_metric([fit.encode(np.asarray(fold)) for fold in background],
                                                   [fit.encode(np.asarray(fold)) for fold in successes], fit.goal)
            if weights is not None:
                projected.weight = weights
    finally:
        world.close()

    def controller(arm, episode_world):
        target = projected if arm.endswith("subspace") else fit
        mode = "local_drift" if arm.startswith("local") else "pooled_drift"
        return DeadlineController(LocalController(episode_world, target, mode))

    for arm in ARMS:
        checking = NumericalEpisodes(family, f"checking:{seed}")
        try:
            if arm == "typed":
                selected, _ = select(checking, typed, BUDGET.screen)
                candidate = typed[selected]
            else:
                candidate = controller(arm, checking)
            proof = normalized_audit(checking, candidate, reference, 4096, 1, 0.0)
        finally:
            checking.close()
        evaluation = NumericalEpisodes(family, f"evaluation:{seed}")
        try:
            if arm != "typed":
                candidate = controller(arm, evaluation)
            cap = evaluation.interface.horizon + 1
            measured = mean(episode(evaluation, evaluation.spent + cap, candidate).returned for _ in range(32))
        finally:
            evaluation.close()
        ok = proof["bound"] > 0
        yield dict(draw=draw, family=family, arm=arm, approved=ok, dimension=dimension, discovered=fit.goal is not None,
                   value=measured, gain=(measured - baseline) / (1 - baseline) if ok else 0.0)


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::2] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        summary.append(dict(family=family, arm=arm, draws=len(group), discovery=sum(r["discovered"] for r in group),
                            approved=sum(r["approved"] for r in group), projected=sum(r["dimension"] > 0 for r in group),
                            dimension=mean(r["dimension"] for r in group), value=mean(r["value"] for r in group),
                            gain=mean(r["gain"] for r in group)))
    write_csv(output / "numeric-goal.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
