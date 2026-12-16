"""Choose local identification windows by measured state and action span."""

import argparse
from itertools import combinations, product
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
from wide_transfer.local_dynamics_geometry_development import independent_value
from wide_transfer.public_readout_development import PublicVector, assess, expose_public
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.stabilizable_feedback_development import REGIMES, WORLDS
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.transport_learner import CheckedTrials


ARMS = ("ordinary", "pooled", "first_step", "checked_span", "circular_span", "circular_full_span")
DRAWS = range(1058600, 1058608)
SHARDS = 4
SMOKE = 1058660
EFFORTS = (.03, .3, 3., 30.)
PROBE_STEPS = 3


class Readout:
    def __init__(self, states, resets, tolerance=.095):
        self.center = np.median(resets, axis=0)
        self.scale = np.maximum(np.quantile(states, .9, axis=0) - np.quantile(states, .1, axis=0), .025)
        _, singular, directions = np.linalg.svd((states - self.center) / self.scale, full_matrices=False)
        self.basis = directions[singular > tolerance * singular[0]].T
        if not self.basis.shape[1]:
            return
        measured = self.encode(resets)
        _, active, tangent = np.linalg.svd(measured, full_matrices=False)
        occupied = tangent[active > .12 * active[0]]
        projection = occupied.T @ occupied
        magnitude = self.basis.T @ np.diag(np.square(self.scale)) @ self.basis
        self.cost = projection @ magnitude @ projection + .04 * magnitude

    def encode(self, state):
        return ((state - self.center) / self.scale) @ self.basis


def collect(pulses, actions, width):
    data = [[], [], [], []]
    for index, trial in enumerate(pulses):
        before = trial.observation
        for age, (_, action, outcome) in enumerate(trial.trace):
            after = outcome.observation
            if action in actions and isinstance(before, PublicVector) and isinstance(after, PublicVector):
                data[index % len(data)].append((before.public[:width], actions.index(action), after.public[:width], age))
            before = after
    if min(map(len, data)) < 64:
        return ()
    return [tuple(np.asarray(col) for col in zip(*group, strict=True)) for group in data]


class CircularReadout:
    def __init__(self, states, held, resets):
        self.pairs = []
        width, used = states.shape[1], set()
        scores = []
        for a, b in combinations(range(width), 2):
            pair = states[:, [a, b]]
            if np.min(np.ptp(pair, axis=0)) < .015:
                continue
            center = pair.mean(axis=0)
            shifted = pair - center
            system = np.column_stack((2 * shifted, np.ones(len(shifted))))
            coefficient, *_ = np.linalg.lstsq(system, np.square(shifted).sum(axis=1), rcond=None)
            origin = coefficient[:2] + center
            radius = float(np.median(np.linalg.norm(pair - origin, axis=1)))
            if radius < .10 or radius > 10:
                continue
            residual = np.abs(np.linalg.norm(held[:, [a, b]] - origin, axis=1) - radius)
            error = float(np.quantile(residual, .95) / radius)
            if error < .001:
                scores.append((error, a, b, origin))
        for _, a, b, origin in sorted(scores, key=lambda item: item[:3]):
            if a in used or b in used:
                continue
            relative = np.median(resets[:, [a, b]], axis=0) - origin
            phase = np.arctan2(*relative)
            self.pairs.append((a, b, origin, phase))
            used.update((a, b))
        self.retained = tuple(i for i in range(width) if i not in used)

    def encode(self, states):
        fields = [states[..., list(self.retained)]]
        for a, b, origin, phase in self.pairs:
            relative = states[..., [a, b]] - origin
            angle = np.arctan2(relative[..., 0], relative[..., 1]) - phase
            wrapped = (angle + np.pi) % (2 * np.pi) - np.pi
            fields.append(wrapped[..., None])
        return np.concatenate(fields, axis=-1)


class LocalFit:
    def __init__(self, groups, readout, commands, ages):
        self.readout, self.commands = readout, commands
        self.ages = ages
        fits, ranks = [], []

        def split(group):
            first, action, following, age = group
            relevant = age < ages
            state = readout.encode(first[relevant])
            design = np.column_stack((state, commands[action[relevant]], np.ones(len(state))))
            return state, design, readout.encode(following[relevant])

        for group in groups[:2]:
            _, design, following = split(group)
            singular = np.linalg.svd(design, compute_uv=False)
            ranks.append(int((singular > .002 * singular[0]).sum()))
            fits.append(ridge(design, following, .015))
        state, design, observed = split(groups[-1])
        total = float(np.square(state - observed).mean())
        self.forecast = max(float(np.square(design @ fit - observed).mean()) for fit in fits) / total if total > 1e-12 else None
        self.rank, self.required = min(ranks), design.shape[1]
        pooled = (fits[0] + fits[1]) / 2
        dimension = state.shape[1]
        self.transition = pooled[:dimension].T
        self.input = pooled[dimension:-1].T
        self.bias = pooled[-1]
        self.offset = commands @ self.input.T
        neutral = int(np.square(self.offset).sum(axis=1).argmin())
        gap = np.eye(dimension) - self.transition
        self.center = np.linalg.solve(gap.T @ gap + .025 * np.eye(dimension), gap.T @ (self.bias + self.offset[neutral]))

    def supported(self):
        return self.rank == self.required and self.forecast is not None and self.forecast < .80


class WindowFeedback:
    representation = Representation()

    def __init__(self, model, actions, fallback, effort, circular=None):
        self.model, self.actions, self.fallback = model, actions, fallback
        self.circular = circular
        self.guards, self.table = {}, {}
        self.cost = solve_discrete_are(model.transition, model.input, model.readout.cost,
                                       effort * np.eye(model.commands.shape[1]))
        self.effort = effort * np.square(model.commands).sum(axis=1)

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1 or not isinstance(context[0], PublicVector):
            return self.fallback
        vector = context[0].public
        observed = vector[:len(vector) // 2]
        if self.circular is not None:
            observed = self.circular.encode(observed)
        state = self.model.readout.encode(observed)
        following = self.model.transition @ state + self.model.bias + self.model.offset - self.model.center
        scores = np.einsum("bi,ij,bj->b", following, self.cost, following) + self.effort
        return self.actions[int(scores.argmin())]


def compare(family, mode, draw):
    make = WORLDS[family]
    seed = f"span-checked-feedback:{family}:{draw}"
    environment = expose_public(make(family, mode, 0, f"training:{seed}"))
    try:
        world = CheckedTrials(environment)
        interface = world.interface
        floor, fallback = interface.fixed_retreat, interface.fallback
        actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {fallback}))
        fit = ReplanningFit(interface, f"learning:{seed}", floor, previous={}, archives={})
        fit.advance(world, INITIAL, INITIAL)
        geometry = measure(world, fit, actions, seed)
        rng, pulses = Random(f"span-pulses:{seed}"), []
        while world.spent + PROBE_STEPS + 2 <= BUDGET.fit:
            commands = ContextPulse(tuple(rng.choices(actions, k=PROBE_STEPS)), interface.horizon, fallback)
            trial = episode(world, BUDGET.fit, commands)
            pulses.append(trial)
            learn_trial(fit, trial, fallback)
        fit.advance(world, BUDGET.fit, BUDGET.fit - world.spent)
        if world.spent != BUDGET.fit or environment.blocked:
            raise ValueError("the compared feedback fits exceeded their common protected evidence budget")
        common = build_bank(fit)
        models, circular, angular = [], None, {}
        if geometry is not None:
            width = len(geometry.center) // 2
            groups = collect(pulses, actions, width)
            if groups:
                states = np.vstack([group[0] for group in groups[:2]])
                resets = np.asarray([trial.observation.public[:width] for trial in pulses if isinstance(trial.observation, PublicVector)])
                if len(resets) >= 32 and np.isfinite(states).all() and np.isfinite(resets).all():
                    readout = Readout(states, resets)
                    if readout.basis.shape[1]:
                        models = [LocalFit(groups, readout, geometry.commands, ages) for ages in (1, PROBE_STEPS)]
                    circular = CircularReadout(states, groups[2][0], resets)
                    if circular.pairs:
                        encoded = [(circular.encode(first), action, circular.encode(last), age) for first, action, last, age in groups]
                        for name, tolerance in (("circular_span", .095), ("circular_full_span", .005)):
                            angular_readout = Readout(circular.encode(states), circular.encode(resets), tolerance)
                            if angular_readout.basis.shape[1]:
                                alternatives = [LocalFit(encoded, angular_readout, geometry.commands, ages) for ages in (1, PROBE_STEPS)]
                                angular[name] = next((model for model in alternatives if model.supported()), None)
    finally:
        environment.close()

    earliest = next((model for model in models if model.supported()), None)
    fitted = dict(zip(("first_step", "pooled"), models), checked_span=earliest, **angular)
    for arm in ARMS:
        model = fitted.get(arm)
        bank, candidates = common.copy(), set()
        for index, effort in enumerate(EFFORTS):
            name = f"span_feedback_{index}"
            bank[name] = common["compact"]
            if model is None or model.forecast is None or model.forecast >= .80:
                continue
            try:
                candidate = WindowFeedback(model, actions, fallback, effort, circular if arm in angular else None)
            except (np.linalg.LinAlgError, ValueError):
                continue
            bank[name] = DeadlineController(candidate)
            candidates.add(name)
        screening = expose_public(make(family, mode, 0, f"screening:{seed}"))
        try:
            selected, _ = select(CheckedTrials(screening), bank, BUDGET.screen)
            if screening.blocked:
                raise ValueError("a span-checked proposal exceeded the protected command interface")
        finally:
            screening.close()
        reward, _, approved, trials = assess(make, family, mode, seed, bank[selected])
        nominated = max(sorted(candidates), key=lambda key: independent_value(make, family, mode, seed, bank[key], "rank", 8), default=None)
        candidate_value = independent_value(make, family, mode, seed, bank[nominated], "validate", 16) if nominated is not None else floor
        yield dict(family=family, regime=mode, draw=draw, arm=arm, ages=model.ages if model is not None else 0,
                   circle_pairs=len(circular.pairs) if circular is not None else 0,
                   rank=model.rank if model is not None else 0, required=model.required if model is not None else 0,
                   forecast=model.forecast if model is not None else None, offered=len(candidates), selected=selected in candidates,
                   approved=approved, value=reward, released=reward if approved else floor, bank_value=candidate_value,
                   paid_loss=any(trial.returned < floor for trial in trials))


def study(family, shard, output, smoke):
    modes = ("stationary",) if smoke else REGIMES
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [r for mode, draw in product(modes, draws) for r in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{k: sum(r[k] for r in group) for k in ("selected", "approved", "paid_loss")},
                          **{k: mean(r[k] for r in group) for k in (
                              "ages", "circle_pairs", "rank", "required", "offered", "value", "released", "bank_value")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "span-checked-feedback.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
