"""Compare local feedback fits with shared state and action response directions."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
from scipy.linalg import solve_discrete_are

from confirmatory.study import write_csv
from online_study.learning import Representation
from wide_transfer.action_geometry_development import ridge
from wide_transfer.core import episode, select
from wide_transfer.direct_feedback_development import INITIAL, measure
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.public_readout_development import PublicVector, assess, expose_public
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.stabilizable_feedback_development import REGIMES, WORLDS
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.transport_learner import CheckedTrials


ARMS = ("ordinary", "full", "local_state", "local_state_and_action", "local_equilibrium")
DRAWS = range(1058100, 1058108)
SHARDS = 4
SMOKE = 1058160
EFFORTS = (.015, .08, .4)
PULSE_LENGTH = 3


def observations(trials, actions):
    groups = [[], [], []]
    for index, trial in enumerate(trials):
        before = trial.observation
        for _, action, outcome in trial.trace:
            after = outcome.observation
            if action in actions and isinstance(before, PublicVector) and isinstance(after, PublicVector):
                groups[index % len(groups)].append((before.public, actions.index(action), after.public))
            before = after
    return tuple(tuple(np.asarray(column) for column in zip(*group, strict=True)) for group in groups if group)


class LocalDynamics:
    def __init__(self, groups, resets, catalogue, reduce):
        self.checked = False
        self.catalogue = catalogue
        data = np.vstack([part[0] for part in groups[:2]])
        self.center = np.median(resets, axis=0)
        self.scale = np.maximum(np.quantile(data, .9, axis=0) - np.quantile(data, .1, axis=0), .025)
        centered = (data - self.center) / self.scale
        if not np.isfinite(centered).all():
            return
        _, spread, directions = np.linalg.svd(centered, full_matrices=False)
        ratio = .10 if reduce else .002
        keep = np.count_nonzero(spread > ratio * spread[0])
        if keep == 0 or keep > 32:
            return
        self.basis = directions[:keep].T
        models = []
        for first, commands, last in groups[:2]:
            start, end = self.encode(first), self.encode(last)
            if len(first) < 2 * (keep + catalogue.shape[1]) or not np.isfinite(end).all():
                return
            features = np.column_stack((np.ones(len(start)), start, catalogue[commands]))
            coefficients = ridge(features, end, .02)
            models.append(coefficients)
        first, commands, last = groups[2]
        start, end = self.encode(first), self.encode(last)
        features = np.column_stack((np.ones(len(start)), start, catalogue[commands]))
        errors = [np.mean(np.square(features @ fit - end)) for fit in models]
        base = np.mean(np.square(start - end))
        if base <= 0 or not np.isfinite(errors).all():
            return
        self.forecast = float(max(errors) / base)
        if self.forecast > .90:
            return
        pooled = (models[0] + models[1]) / 2
        self.drift = pooled[0]
        self.transition = pooled[1:keep + 1].T
        self.actuation = pooled[keep + 1:].T
        self.offsets = catalogue @ self.actuation.T
        self.checked = True

    def encode(self, observed):
        return ((observed - self.center) / self.scale) @ self.basis


class InfiniteHorizonFeedback:
    representation = Representation()

    def __init__(self, dynamics, actions, fallback, effort, target):
        self.dynamics, self.actions, self.fallback = dynamics, actions, fallback
        self.target = target
        self.guards, self.table = {}, {}
        state, control = dynamics.transition.shape[0], dynamics.actuation.shape[1]
        self.cost = solve_discrete_are(dynamics.transition, dynamics.actuation, np.eye(state), effort * np.eye(control))
        self.effort = effort * np.square(dynamics.catalogue).sum(axis=1)

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1 or not isinstance(context[0], PublicVector):
            return self.fallback
        z = self.dynamics.encode(context[0].public)
        following = self.dynamics.transition @ z + self.dynamics.drift + self.dynamics.offsets - self.target
        scores = np.einsum("bi,ij,bj->b", following, self.cost, following) + self.effort
        return self.actions[int(scores.argmin())]


def independent_value(make, family, mode, seed, policy, stage, resets):
    environment = expose_public(make(family, mode, 0, f"{stage}:{seed}"))
    try:
        world = CheckedTrials(environment)
        cap = world.interface.horizon + 1
        scores = [episode(world, world.spent + cap, policy).returned for _ in range(resets)]
        if environment.blocked or min(scores) < world.interface.fixed_retreat:
            raise ValueError("the assessed local feedback exceeded the protected interface")
        return mean(scores)
    finally:
        environment.close()


def compare(family, mode, draw):
    make = WORLDS[family]
    seed = f"local-dynamics-geometry:{family}:{draw}"
    source = expose_public(make(family, mode, 0, f"training:{seed}"))
    try:
        world = CheckedTrials(source)
        interface = world.interface
        floor, fallback = interface.fixed_retreat, interface.fallback
        actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {fallback}))
        fit = ReplanningFit(interface, f"learner:{seed}", floor, previous={}, archives={})
        fit.advance(world, INITIAL, INITIAL)
        geometry = measure(world, fit, actions, seed)
        pulses, rng = [], Random(f"local-fit-pulses:{seed}")
        count = min(interface.horizon - 1, PULSE_LENGTH)
        while world.spent + count + 2 <= BUDGET.fit:
            policy = ContextPulse(tuple(rng.choices(actions, k=count)), interface.horizon, fallback)
            trace = episode(world, BUDGET.fit, policy)
            pulses.append(trace)
            learn_trial(fit, trace, fallback)
        fit.advance(world, BUDGET.fit, BUDGET.fit - world.spent)
        if world.spent != BUDGET.fit or source.blocked:
            raise ValueError("local dynamics fit exceeded the protected probe allocation")
        common = build_bank(fit)
        groups = observations(pulses, actions)
        resets = np.asarray([probe.observation.public for probe in pulses if isinstance(probe.observation, PublicVector)])
    finally:
        source.close()

    for arm in ARMS:
        model = None
        shared_actuation = arm in ("local_state_and_action", "local_equilibrium")
        geometry_missing = shared_actuation and geometry is None
        if arm != "ordinary" and len(groups) == 3 and len(resets) >= 32 and not geometry_missing:
            one_hot = np.eye(len(actions)) - 1 / len(actions)
            catalogue = geometry.commands if shared_actuation else one_hot
            model = LocalDynamics(groups, resets, catalogue, reduce=arm != "full")
        target = None
        if model is not None and model.checked:
            target = np.zeros(model.transition.shape[0])
            if arm == "local_equilibrium":
                neutral = int(np.square(model.offsets).sum(axis=1).argmin())
                target, *_ = np.linalg.lstsq(np.eye(len(target)) - model.transition, model.drift + model.offsets[neutral], rcond=None)
                if not np.isfinite(target).all() or np.max(abs(target)) > 3:
                    target = None
        bank, offered = common.copy(), set()
        for index, effort in enumerate(EFFORTS):
            name = f"local_feedback_{index}"
            bank[name] = common["compact"]
            if target is not None:
                try:
                    policy = InfiniteHorizonFeedback(model, actions, fallback, effort, target)
                except (np.linalg.LinAlgError, ValueError):
                    continue
                if np.isfinite(policy.cost).all():
                    bank[name] = DeadlineController(policy)
                    offered.add(name)
        screening = expose_public(make(family, mode, 0, f"screening:{seed}"))
        try:
            selected, _ = select(CheckedTrials(screening), bank, BUDGET.screen)
            if screening.blocked:
                raise ValueError("a local dynamics controller left the protected command catalogue")
        finally:
            screening.close()
        value, _, certified, trials = assess(make, family, mode, seed, bank[selected])
        nominated = max(sorted(offered), key=lambda name: independent_value(make, family, mode, seed, bank[name], "bank-rank", 8),
                        default=None)
        checked_bank = independent_value(make, family, mode, seed, bank[nominated], "bank-validation", 16) if nominated is not None else floor
        yield dict(family=family, regime=mode, draw=draw, arm=arm, geometry=geometry is not None,
                   pulses=len(pulses), forecast=getattr(model, "forecast", None),
                   target_shift=float(np.linalg.norm(target)) if target is not None else None,
                   state_dimension=model.basis.shape[1] if model is not None and hasattr(model, "basis") else 0,
                   offered=len(offered), selected=selected in offered, approved=certified,
                   paid_loss=any(trial.returned < floor for trial in trials), value=value, released=value if certified else floor,
                   feedback_bank_value=checked_bank)


def study(family, shard, output, smoke):
    modes = ("stationary",) if smoke else REGIMES
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for draw, mode in product(draws, modes) for row in compare(family, mode, draw)]
    summary = []
    for mode, arm in product(modes, ARMS):
        group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        forecasts = [r["forecast"] for r in group if r["forecast"] is not None]
        targets = [r["target_shift"] for r in group if r["target_shift"] is not None]
        summary.append(dict(family=family, regime=mode, arm=arm, draws=len(group), forecast=mean(forecasts) if forecasts else None,
                            target_shift=mean(targets) if targets else None,
                            **{key: sum(r[key] for r in group) for key in ("geometry", "selected", "approved", "paid_loss")},
                            **{key: mean(r[key] for r in group) for key in ("pulses", "state_dimension", "offered", "value", "released", "feedback_bank_value")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "local-dynamics-geometry.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
