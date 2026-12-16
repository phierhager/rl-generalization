"""Test whether an inferred low-actuation equilibrium helps discover rewarded control."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Representation
from wide_transfer.action_geometry_development import ridge
from wide_transfer.checked_command_panel import NativeEpisodes
from wide_transfer.core import episode, select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.public_readout_development import PublicVector, assess, expose_public
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.return_feedback_development import WORLDS as PREVIOUS_WORLDS
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.transport_learner import CheckedTrials


WORLDS = {"procedural_lqr": NativeEpisodes, **{k: PREVIOUS_WORLDS[k] for k in ("reacher", "ball_in_cup")}}
REGIMES = ("stationary", "dynamics", "observation")
ARMS = ("ordinary", "one_step", "finite_horizon")
DRAWS = range(1055800, 1055808)
SHARDS = 4
PROBE_LENGTH = 24
EFFORT_WEIGHTS = (.01, .1, 1.0, 10.0, 100.0)


class LearnedDynamics:
    def __init__(self, trials, actions):
        self.actions = np.asarray(actions)
        self.checked = False
        self.validation_ratio = None
        groups = [[], [], []]
        for index, trial in enumerate(trials):
            previous = trial.observation
            for _, command, outcome in trial.trace:
                following = outcome.observation
                if command in actions and isinstance(previous, PublicVector) and isinstance(following, PublicVector):
                    groups[index % 3].append((previous.public, command, following.public))
                previous = following
        if any(len(group) < 3 * len(actions) for group in groups):
            return
        if any(not np.isfinite(fields).all() for group in groups for first, _, last in group for fields in (first, last)):
            return
        samples = np.asarray([state for group in groups[:2] for state, _, _ in group])
        low, center, high = np.quantile(samples, (.10, .50, .90), axis=0)
        self.active = high - low > 1e-8
        self.center, self.scale = center[self.active], np.maximum((high - low)[self.active], .025)
        if not 0 < len(self.center) <= 64:
            return

        def design(group):
            previous, commands, following = (np.asarray(field) for field in zip(*group, strict=True))
            return self.encode(previous), commands[:, None] == self.actions, self.encode(following)

        fitted = []
        neutral = []
        for group in groups[:2]:
            state, one_hot, next_state = design(group)
            if np.min(one_hot.sum(axis=0)) < 2:
                return
            coeff = ridge(np.column_stack((state, one_hot)), next_state, .10)
            offsets = coeff[-len(actions):]
            neutral.append(int(np.argmin(np.linalg.norm(offsets - offsets.mean(axis=0), axis=1))))
            fitted.append(coeff)
        state, one_hot, next_state = design(groups[2])
        persistence = np.mean((state - next_state)**2)
        if persistence <= 1e-12:
            return
        features = np.column_stack((state, one_hot))
        self.validation_ratio = max(float(np.mean((features @ model - next_state)**2) / persistence) for model in fitted)
        if self.validation_ratio > .90 or neutral[0] != neutral[1]:
            return

        size = len(self.center)
        coeff = (fitted[0] + fitted[1]) / 2
        self.transition = coeff[:size].T
        self.offsets = coeff[size:]
        self.neutral = neutral[0]
        self.equilibrium, *_ = np.linalg.lstsq(np.eye(size) - self.transition, self.offsets[self.neutral], rcond=None)
        if np.max(abs(self.equilibrium)) > 2 or max(abs(np.linalg.eigvals(self.transition))) > 1.10:
            return
        self.effect = self.offsets - self.offsets[self.neutral]
        effect_power = np.sum(self.effect**2, axis=1)
        measurable = effect_power[effect_power > 1e-10]
        if not measurable.size:
            return
        self.effort_scale = float(np.median(measurable))
        levels = np.arange(len(self.active))[self.active] < len(self.active) // 2
        self.state_cost = np.diag(np.where(levels, 1.0, .05))
        self.checked = True

    def encode(self, state):
        return (state[..., self.active] - self.center) / self.scale


class EquilibriumPolicy:
    representation = Representation()

    def __init__(self, model, horizon, fallback, effort, lookahead):
        self.model, self.fallback = model, fallback
        self.guards, self.table = {}, {}
        effort /= model.effort_scale
        directions = model.effect.T / np.sqrt(len(model.actions))
        self.costs = [model.state_cost]
        addition = np.eye(directions.shape[1]) * effort
        for _ in range(min(lookahead, horizon) - 1):
            cost = self.costs[-1]
            cross = directions.T @ cost @ model.transition
            factor = directions.T @ cost @ directions + addition
            next_cost = model.state_cost + model.transition.T @ cost @ model.transition - cross.T @ np.linalg.solve(factor, cross)
            self.costs.append((next_cost + next_cost.T) / 2)
        self.effort = effort * np.sum(model.effect**2, axis=1)

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1 or not isinstance(context[0], PublicVector):
            return self.fallback
        state = self.model.encode(context[0].public)
        predicted = self.model.transition @ state + self.model.offsets - self.model.equilibrium
        cost = self.costs[min(remaining - 2, len(self.costs) - 1)]
        scores = np.einsum("bi,ij,bj->b", predicted, cost, predicted) + self.effort
        return int(self.model.actions[np.argmin(scores)])


def compare(family, mode, draw):
    make = WORLDS[family]
    seed = f"equilibrium-feedback:{family}:{draw}"
    environment = expose_public(make(family, mode, 0, f"training:{seed}"))
    try:
        world = CheckedTrials(environment)
        interface = world.interface
        floor, fallback, horizon = interface.fixed_retreat, interface.fallback, interface.horizon
        fit = ReplanningFit(interface, seed, floor, previous={}, archives={})
        prefix = BUDGET.fit // 2
        fit.advance(world, prefix, prefix)
        actions = tuple(sorted((set(interface.deployment) & set(interface.protected)) - {fallback}))
        random = Random(f"one-step-probes:{seed}")
        probes = []
        length = min(PROBE_LENGTH, horizon - 1)
        while actions and world.spent + length + 2 <= BUDGET.fit:
            policy = ContextPulse(tuple(random.choices(actions, k=length)), horizon, fallback)
            explored = episode(world, BUDGET.fit, policy)
            probes.append(explored)
            learn_trial(fit, explored, fallback)
        fit.advance(world, BUDGET.fit, BUDGET.fit - world.spent)
        if world.spent != BUDGET.fit or environment.blocked:
            raise ValueError("the shared fit exceeded the protected interaction budget")
        model = LearnedDynamics(probes, actions)
        original = build_bank(fit)
        rewarded = sum(t.returned > floor + 1e-8 for t in fit.trials)
    finally:
        environment.close()

    for arm in ARMS:
        bank = dict(original)
        lookahead = 1 if arm == "one_step" else horizon
        offered = model.checked and arm != "ordinary"
        for i, effort in enumerate(EFFORT_WEIGHTS):
            if offered:
                candidate = EquilibriumPolicy(model, horizon, fallback, effort, lookahead)
                bank[f"equilibrium_{i}"] = DeadlineController(candidate)
            else:
                bank[f"equilibrium_{i}"] = original["compact"]
        screening = expose_public(make(family, mode, 0, f"screening:{seed}"))
        try:
            selected, _ = select(CheckedTrials(screening), bank, BUDGET.screen)
        finally:
            screening.close()
        value, _, approved, trials = assess(make, family, mode, seed, bank[selected])
        yield dict(family=family, regime=mode, draw=draw, arm=arm, model_checked=model.checked,
                   validation_ratio=model.validation_ratio, rewarded_fit=rewarded,
                   neutral=int(model.actions[model.neutral]) if model.checked else None,
                   effect_scale=model.effort_scale if model.checked else None,
                   selected_equilibrium=offered and selected.startswith("equilibrium_"),
                   approved=approved, released=value if approved else floor, value=value,
                   paid_loss=any(t.returned < floor for t in trials))


def study(family, shard, output):
    rows = [r for draw, mode in product(DRAWS[shard::SHARDS], REGIMES) for r in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(REGIMES, ARMS):
        group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{f:sum(r[f] for r in group) for f in ("model_checked", "selected_equilibrium", "approved", "paid_loss")},
                          **{f:mean(r[f] for r in group) for f in ("rewarded_fit", "value", "released")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "equilibrium-feedback.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))
