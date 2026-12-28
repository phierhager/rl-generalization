"""Compare open-loop screening with a shared closed-loop stability check."""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.core import select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.equilibrium_feedback_development import EFFORT_WEIGHTS, REGIMES, WORLDS as NUMERICAL_TASKS, LearnedDynamics
from wide_transfer.equilibrium_feedback_loop import FeedbackFit, RecordedEquilibrium
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.public_readout_development import assess, expose_public
from wide_transfer.relative_feedback_native_panel import NativeEpisodes
from wide_transfer.structured_decisions import build_bank
from wide_transfer.transport_learner import CheckedTrials


WORLDS = {"double_pendulum": NativeEpisodes, **{f: NUMERICAL_TASKS[f] for f in ("procedural_lqr", "reacher")}}
ARMS = ("ordinary", "open_loop", "forecast_only", "closed_loop", "finite_trajectory", "initial_local")
DRAWS = range(1057200, 1057208)
SMOKE = 1057260
SHARDS = 4
FLAGS = ("offered", "selected_feedback", "approved", "paid_loss")
VALUES = ("released", "value", "proposals")


def allow_unstable(model):
    if model is None or not hasattr(model, "equilibrium") or np.max(np.abs(model.equilibrium)) > 2:
        return None
    if not model.checked:
        model.effect = model.offsets - model.offsets[model.neutral]
        power = np.sum(model.effect**2, axis=1)
        informative = power[power > 1e-10]
        if not informative.size:
            return None
        model.effort_scale = float(np.median(informative))
        levels = np.arange(len(model.active))[model.active] < len(model.active) // 2
        model.state_cost = np.diag(np.where(levels, 1.0, .05))
    return model


def contracts(policy, model, checks, weight):
    metric = policy.costs[-1]
    basis = model.effect.T / np.sqrt(len(model.actions))
    regularizer = np.eye(len(model.actions)) * weight / model.effort_scale
    try:
        gain = np.linalg.solve(basis.T @ metric @ basis + regularizer, basis.T @ metric @ model.transition)
        root = np.linalg.cholesky(metric).T
        for other in checks:
            if (other is None or not np.array_equal(other.active, model.active) or other.neutral != model.neutral):
                return False
            ratio = other.scale / model.scale
            transition = other.transition * ratio[:, None] / ratio
            directions = other.effect.T * ratio[:, None] / np.sqrt(len(model.actions))
            feedback = transition - directions @ gain
            weighted = np.linalg.solve(root.T, (root @ feedback).T).T
            if np.linalg.norm(weighted, ord=2) >= 1 - 1e-6:
                return False
    except np.linalg.LinAlgError:
        return False
    return True


def improves_within_readout(policy, model, checks, starts, horizon):
    if len(starts) < 8:
        return False
    length = min(32, horizon - 1)
    weights = model.state_cost.diagonal()
    penalty_cap = 4 * weights.sum()
    for other in checks:
        if other is None or not np.array_equal(other.active, model.active):
            return False
        pursued = retreat = other.encode(starts)
        ratio = other.scale / model.scale
        shift = (other.center - model.center) / model.scale
        costs = np.zeros(len(starts))
        neutral_costs = np.zeros(len(starts))
        supported = 0
        for step in range(length):
            remaining = horizon - step
            encoded = pursued * ratio + shift
            prediction = (encoded @ model.transition.T)[:, None, :] + model.offsets - model.equilibrium
            cost = policy.costs[min(remaining - 2, len(policy.costs) - 1)]
            objective = np.einsum("bai,ij,baj->ba", prediction, cost, prediction) + policy.effort
            chosen = np.argmin(objective, axis=1)
            pursued = pursued @ other.transition.T + other.offsets[chosen]
            retreat = retreat @ other.transition.T + other.offsets[model.neutral]
            controlled = pursued * ratio + shift
            reference = retreat * ratio + shift
            costs += np.minimum(penalty_cap, (controlled - model.equilibrium)**2 @ weights + policy.effort[chosen])
            neutral_costs += np.minimum(penalty_cap, (reference - model.equilibrium)**2 @ weights)
            supported += int((np.abs(controlled).max(axis=1) <= 2).sum())
        if supported < .75 * len(starts) * length or costs.mean() >= .90 * neutral_costs.mean():
            return False
    return True


def compare(family, mode, draw):
    seed = f"stabilizable-feedback:{family}:{draw}"
    make = WORLDS[family]
    training = expose_public(make(family, mode, 0, f"training:{seed}"))
    try:
        world = CheckedTrials(training)
        interface = world.interface
        fit = FeedbackFit(interface, f"learner:{seed}", interface.fixed_retreat, enable_feedback=False)
        fit.advance(world, BUDGET.fit, BUDGET.fit)
        baseline = {name: policy for name, policy in build_bank(fit).items() if not name.startswith("equilibrium_")}
        primary = fit.model
        open_loop = primary is not None and primary.checked
        usable = allow_unstable(primary)
        radius = max(abs(np.linalg.eigvals(primary.transition))) if primary is not None and hasattr(primary, "transition") else None
        ratio = primary.validation_ratio if primary is not None else None
        checks = (tuple(allow_unstable(LearnedDynamics(fit.probes[fold::2], tuple(map(int, primary.actions)))) for fold in (0, 1))
                  if usable is not None else ())
        starts = np.asarray([trial.observation.public for trial in (fit.probes or ())[2::3][:24]])
        local = None
        if primary is not None:
            short = [replace(trial, trace=trial.trace[:3]) for trial in fit.probes]
            local = allow_unstable(LearnedDynamics(short, tuple(map(int, primary.actions))))
        if training.blocked or world.spent != BUDGET.fit:
            raise ValueError("the common protected fitting transcript left its charged budget")
    finally:
        training.close()

    programs, constrained, finite, localized = {}, {}, {}, {}
    for index, weight in enumerate(EFFORT_WEIGHTS):
        key = f"equilibrium_{index}"
        for model, options in ((usable, programs), (local, localized)):
            if model is None:
                continue
            try:
                policy = RecordedEquilibrium(model, interface.horizon, interface.fallback, weight, interface.horizon)
            except np.linalg.LinAlgError:
                continue
            if not np.isfinite(policy.costs).all():
                continue
            options[key] = DeadlineController(policy)
            if options is programs:
                if contracts(policy, usable, (usable, *checks), weight):
                    constrained[key] = programs[key]
                if improves_within_readout(policy, usable, (usable, *checks), starts, interface.horizon):
                    finite[key] = programs[key]
    offers = {"ordinary": {}, "open_loop": programs if open_loop else {}, "forecast_only": programs,
              "closed_loop": constrained, "finite_trajectory": finite, "initial_local": localized}
    for arm in ARMS:
        variants = {f"equilibrium_{i}": baseline["compact"] for i in range(len(EFFORT_WEIGHTS))}
        bank = dict(baseline, **variants)
        options = offers[arm]
        bank.update(options)
        screening = expose_public(make(family, mode, 0, f"screening:{seed}"))
        try:
            selected, _ = select(CheckedTrials(screening), bank, BUDGET.screen)
            if screening.blocked:
                raise ValueError("the screened policy used a command outside the catalogue")
        finally:
            screening.close()
        value, _, approved, trials = assess(make, family, mode, seed, bank[selected])
        yield dict(family=family, regime=mode, arm=arm, draw=draw, radius=float(radius) if radius is not None else None,
                   forecast_error=ratio, independent_fits=sum(check is not None for check in checks),
                   local_forecast_error=local.validation_ratio if local is not None else None,
                   offered=bool(options), proposals=len(options), selected_feedback=selected in options,
                   approved=approved, value=value, released=value if approved else interface.fixed_retreat,
                   paid_loss=any(trial.returned < interface.fixed_retreat for trial in trials))


def study(family, shard, output, smoke):
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    modes = ("stationary",) if smoke else REGIMES
    rows = [row for draw, mode in product(draws, modes) for row in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        subset = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(subset),
                          **{f: sum(r[f] for r in subset) for f in FLAGS},
                          **{f: mean(r[f] for r in subset) for f in VALUES}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "stabilizable-feedback.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
