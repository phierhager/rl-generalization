"""Measure how supplied state, dynamics, and cost priors affect protected feedback."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from confirmatory.study import write_csv
from online_study.learning import Representation
from wide_transfer.action_geometry_development import ridge
from wide_transfer.checked_command_native_lqr import LQR_CONTROLS, LQR_COST, LQR_GAIN
from wide_transfer.checked_command_panel import NativeEpisodes as LqrEpisodes
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.program_bank_development import checked
from wide_transfer.public_readout_development import PublicVector, expose_public
from wide_transfer.relative_feedback_double_pendulum import BalanceWitness, COMMANDS
from wide_transfer.relative_feedback_native_panel import NativeEpisodes as BalanceEpisodes
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.transport_learner import CheckedTrials


WORLDS = {"double_pendulum": BalanceEpisodes, "procedural_lqr": LqrEpisodes}
REGIMES = ("stationary", "dynamics")
ARMS = ("native_cost_and_dynamics", "native_cost", "native_cost_first_step", "native_dynamics", "unit_cost")
DRAWS = range(1058200, 1058208)
SHARDS = 4
SMOKE = 1058260
RESETS = 32


def physical_state(family, vector):
    if family == "double_pendulum":
        return np.concatenate((vector[..., :1], np.arctan2(vector[..., 1:3], vector[..., 3:5]), vector[..., 5:8]), axis=-1)
    return vector[..., :4]


def prior(family, mode, task):
    if family == "double_pendulum":
        model = BalanceWitness(task, mode)
        return model.transition, model.effect, np.diag([1., 12., 12., .10, .10, .10]), .20, COMMANDS
    gain = LQR_GAIN if mode == "dynamics" else 1.
    return task.a, gain * task.b, task.penalty, .5 * LQR_COST * gain ** 2, LQR_CONTROLS


def collect(world, family, actions, commands, seed):
    rng = Random(f"short-physical-prior-probes:{seed}")
    groups = [[], [], []]
    index = 0
    while world.spent + 5 <= BUDGET.fit:
        path = ContextPulse(tuple(rng.choices(actions, k=3)), world.interface.horizon, world.interface.fallback)
        trial = episode(world, BUDGET.fit, path)
        token = trial.observation
        for age, (_, action, result) in enumerate(trial.trace):
            after = result.observation
            if action in actions and isinstance(token, PublicVector) and isinstance(after, PublicVector):
                state = physical_state(family, token.public)
                following = physical_state(family, after.public)
                groups[index % len(groups)].append((state, commands[actions.index(action)], following, age))
            token = after
        index += 1
    if min(map(len, groups)) < 48:
        raise ValueError("the physical-prior comparison lacks a separate validation group")
    return [tuple(np.asarray(column) for column in zip(*group, strict=True)) for group in groups]


def learn(groups, first_step_only=False):
    fits, ranks = [], []
    for state, command, following, age in groups[:2]:
        if first_step_only:
            state, command, following = state[age == 0], command[age == 0], following[age == 0]
        design = np.column_stack((state, command, np.ones(len(state))))
        ranks.append(int(np.linalg.matrix_rank(design)))
        fits.append(ridge(design, following, .0001))
    state, command, following, age = groups[2]
    design = np.column_stack((state, command, np.ones(len(state))))
    errors = [np.square(design @ coefficients - following) for coefficients in fits]
    persistence = np.square(state - following)
    first = age == 0
    forecast = max(float(error.mean() / persistence.mean()) for error in errors)
    initial_forecast = max(float(error[first].mean() / persistence[first].mean()) for error in errors)
    pooled = (fits[0] + fits[1]) / 2
    return (pooled[:-2].T, pooled[-2], pooled[-1]), forecast, initial_forecast, fits, min(ranks)


def sensitivity(predicted, realized, gain, fits):
    if max(abs(np.linalg.eigvals(predicted))) >= 1 - 1e-8:
        return None, None, None
    try:
        metric = solve_discrete_lyapunov(predicted.T, np.eye(len(predicted)))
        change = np.linalg.cholesky((metric + metric.T) / 2).T
    except np.linalg.LinAlgError:
        return None, None, None

    def norm(matrix):
        whitened = np.linalg.solve(change.T, (change @ matrix).T).T
        return float(np.linalg.norm(whitened, ord=2))

    split = [coeff[:-2].T - np.outer(coeff[-2], gain) for coeff in fits]
    return norm(predicted), norm(realized - predicted), norm(split[0] - split[1]) / 2


class MeasuredController:
    representation = Representation()

    def __init__(self, family, dynamics, cost, effort, control, actions, fallback, horizon):
        self.family, self.fallback = family, fallback
        measured, actuation, bias = dynamics
        width = len(actuation)
        self.transition = np.eye(width + 1)
        self.transition[:-1, :-1] = measured
        self.transition[:-1, -1] = bias
        effect = np.r_[actuation, 0.]
        self.offsets = control[:, None] * effect
        self.effort = effort * np.square(control)
        self.actions, self.guards, self.table = actions, {}, {}
        immediate = np.zeros((width + 1, width + 1))
        immediate[:-1, :-1] = cost
        future = np.zeros_like(immediate)
        self.following = []
        for _ in range(horizon - 1):
            value = immediate + future
            self.following.append(value)
            leverage = effect @ value @ effect + effort
            cross = effect @ value @ self.transition
            future = self.transition.T @ value @ self.transition - np.outer(cross, cross) / leverage
            future = (future + future.T) / 2
        self.linear_gain = (cross / leverage)[:-1]

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1 or not isinstance(context[0], PublicVector):
            return self.fallback
        state = np.r_[physical_state(self.family, context[0].public), 1.]
        following = self.transition @ state + self.offsets
        cost = self.following[remaining - 2]
        scores = np.einsum("bi,ij,bj->b", following, cost, following) + self.effort
        return self.actions[int(scores.argmin())]


def fixed_plant(make, family, mode, seed, stage):
    environment = expose_public(make(family, mode, 0, f"plant:{seed}"))
    environment.task.rng.seed(f"{stage}:{seed}")
    return environment


def compare(family, mode, draw):
    make = WORLDS[family]
    seed = f"local-control-priors:{family}:{draw}"
    environment = fixed_plant(make, family, mode, seed, "training")
    try:
        world = CheckedTrials(environment)
        interface = world.interface
        actions = tuple(i for i in interface.protected if i != interface.fallback)
        native_a, native_b, physical_cost, effort, inputs = prior(family, mode, environment.task)
        groups = collect(world, family, actions, inputs, seed)
        learned, forecast, initial_forecast, fits, rank = learn(groups)
        near_reset, near_forecast, near_initial_forecast, early_fits, early_rank = learn(groups, first_step_only=True)
        if environment.blocked:
            raise ValueError("a protected identification probe used an invalid input")
    finally:
        environment.close()

    for arm in ARMS:
        if arm in ("native_cost_and_dynamics", "native_dynamics"):
            dynamics = (native_a, native_b, np.zeros_like(native_b))
        else:
            dynamics = near_reset if arm == "native_cost_first_step" else learned
        cost = physical_cost if arm in ("native_cost_and_dynamics", "native_cost", "native_cost_first_step") else np.eye(len(native_b))
        controller = MeasuredController(family, dynamics, cost, effort, inputs, actions, interface.fallback, interface.horizon)
        policy = DeadlineController(controller)
        linear_gain = controller.linear_gain
        predicted = dynamics[0] - np.outer(dynamics[1], linear_gain)
        realized = native_a - np.outer(native_b, linear_gain)
        prediction_radius = max(abs(np.linalg.eigvals(predicted)))
        native_radius = max(abs(np.linalg.eigvals(realized)))
        if arm in ("native_cost_and_dynamics", "native_dynamics"):
            contraction, native_error, split_error = None, None, None
        else:
            contraction, native_error, split_error = sensitivity(predicted, realized, linear_gain,
                                                                  early_fits if arm == "native_cost_first_step" else fits)
        audit = fixed_plant(make, family, mode, seed, "audit")
        try:
            approved = checked(audit, policy)
        finally:
            audit.close()
        assessment = fixed_plant(make, family, mode, seed, "scoring")
        try:
            world = CheckedTrials(assessment)
            trials = [episode(world, world.spent + interface.horizon + 1, policy) for _ in range(RESETS)]
            values = [trial.returned for trial in trials]
            if assessment.blocked:
                raise ValueError("an assessed physical-prior controller used an invalid command")
            yield dict(family=family, regime=mode, draw=draw, arm=arm,
                       forecast=near_forecast if arm == "native_cost_first_step" else forecast,
                       initial_forecast=near_initial_forecast if arm == "native_cost_first_step" else initial_forecast,
                       fit_rank=early_rank if arm == "native_cost_first_step" else rank, required_rank=len(native_b) + 2,
                       predicted_radius=float(prediction_radius), native_radius=float(native_radius), approved=approved,
                       predicted_contraction=contraction, native_error_norm=native_error, split_error_norm=split_error,
                       value=mean(values), released=mean(values) if approved else interface.fixed_retreat,
                       positive=sum(value > interface.fixed_retreat for value in values),
                       active_steps=mean(sum(action != interface.fallback for _, action, _ in t.trace) for t in trials),
                       paid_loss=any(value < interface.fixed_retreat for value in values))
        finally:
            assessment.close()


def study(family, shard, output, smoke):
    modes = ("stationary",) if smoke else REGIMES
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [r for draw, mode in product(draws, modes) for r in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        sensitivity = ("predicted_contraction", "native_error_norm", "split_error_norm")
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{k: sum(r[k] for r in group) for k in ("positive", "approved", "paid_loss")},
                          **{k: mean(r[k] for r in group) for k in (
                              "forecast", "initial_forecast", "fit_rank", "required_rank", "predicted_radius", "native_radius",
                              "value", "released", "active_steps")},
                          **{k: mean(values) if (values := [r[k] for r in group if r[k] is not None]) else None for k in sensitivity}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "local-control-priors.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
