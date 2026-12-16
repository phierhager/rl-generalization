"""Propose checked history feedback without adding or changing exploration probes."""

import argparse
import json
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import structural_portfolio_learner as learner
from wide_transfer.action_geometry_development import ridge
from wide_transfer.assignment_portfolio_development import AssignmentBank
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.history_span_feedback_development import History, HistoryFeedback, collect_history, models
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.panel import REGIMES
from wide_transfer.public_readout_development import PublicVector, expose_public
from wide_transfer.relative_feedback_native_panel import NativeEpisodes
from wide_transfer.span_checked_feedback_development import EFFORTS, WORLDS as NUMERICAL, CircularReadout, Readout, collect
from wide_transfer.study import ticket_at
from wide_transfer.transport_learner import CheckedTrials


WORLDS = dict(NUMERICAL, sudoku=NativeEpisodes)
ARMS = ("frozen", "matched_slots", "instantaneous", "history_portfolio")
DRAWS = range(1059600, 1059608)
SHARDS = 4
SMOKE = 1059660


def commands_from(groups, actions):
    effects = []
    for first, command, following, ages in groups[:2]:
        initial = ages == 0
        first, command, following = first[initial], command[initial], following[initial]
        tags = command[:, None] == np.arange(len(actions))
        if (tags.sum(axis=0) < 3).any():
            return None
        location = np.median(first, axis=0)
        scale = np.maximum(np.quantile(first, .9, axis=0) - np.quantile(first, .1, axis=0), .025)
        effects_at_reset = ridge(np.column_stack(((first - location) / scale, tags)), (following - first) / scale, .10)[-len(actions):]
        effects.append(effects_at_reset - effects_at_reset.mean(axis=0))
    sizes = [np.linalg.norm(effect) for effect in effects]
    if min(sizes) < 1e-6 or np.sum(effects[0] * effects[1]) / np.prod(sizes) < .85:
        return None
    estimate = (effects[0] + effects[1]) / 2
    _, singular, directions = np.linalg.svd(estimate, full_matrices=False)
    mass = np.cumsum(singular**2) / np.sum(singular**2)
    keep = min(3, int(np.searchsorted(mass, .85)) + 1)
    if mass[keep - 1] < .70:
        return None
    coordinates = estimate @ directions[:keep].T
    return coordinates / np.maximum(np.abs(coordinates).max(axis=0), 1e-8)


class RecordedWindow(HistoryFeedback):
    def contradiction(self, context, action, result):
        return False

    def record(self):
        circular = self.transform.circular
        geometry = ({"pairs": [(a, b, origin.tolist(), phase) for a, b, origin, phase in circular.pairs],
                     "retained": list(circular.retained)} if circular else None)
        readout = {key: getattr(self.model.readout, key).tolist() for key in ("basis", "center", "scale")}
        dynamics = {key: getattr(self.model, key).tolist() for key in ("transition", "bias", "offset", "center")}
        return dict(window_feedback=dict(mode=self.transform.mode, controls=self.transform.commands[:-1].tolist(),
                                         geometry=geometry, readout=readout, dynamics=dynamics, actions=list(self.actions),
                                         cost=self.cost.tolist(), effort=self.effort.tolist()),
                    rows=[], fallback=self.fallback)

    @classmethod
    def from_record(cls, record):
        data = record["window_feedback"]
        circular = CircularReadout.__new__(CircularReadout)
        circle = data["geometry"]
        circular.pairs = [(a, b, np.asarray(origin), phase) for a, b, origin, phase in circle["pairs"]] if circle else []
        circular.retained = tuple(circle["retained"]) if circle else ()
        policy = cls.__new__(cls)
        policy.transform = History(data["mode"], circular, np.asarray(data["controls"]))
        policy.actions, policy.fallback = tuple(data["actions"]), record["fallback"]
        policy.action_index = {action: index for index, action in enumerate(policy.actions)}
        state = Readout.__new__(Readout)
        vars(state).update({key: np.asarray(value) for key, value in data["readout"].items()})
        policy.model = SimpleNamespace(readout=state, **{key: np.asarray(value) for key, value in data["dynamics"].items()})
        policy.cost, policy.effort = np.asarray(data["cost"]), np.asarray(data["effort"])
        policy.circular = None
        policy.guards, policy.table = {}, {}
        return policy


def window(record):
    return (record or {}).get("deadline", {}).get("window_feedback")


class SharedProbeFit(AssignmentBank):
    def __init__(self, interface, seed, baseline, enable_feedback, method, arm):
        super().__init__(interface, seed, baseline, enable_feedback, method)
        self.arm = arm
        self.windows = None

    def from_probes(self):
        if not self.probes or not isinstance(self.probes[0].observation, PublicVector):
            return {}
        interface = self.envelope
        fallback = interface.fallback
        actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {fallback}))
        width = len(self.probes[0].observation.public) // 2
        if len(actions) > 32 or not 0 < width <= 64:
            return {}
        resets = np.asarray([trial.observation.public[:width] for trial in self.probes if isinstance(trial.observation, PublicVector)])
        if len(resets) < 32 or not np.isfinite(resets).all() or np.allclose(resets, np.rint(resets), atol=1e-6, rtol=0):
            return {}
        static = collect(self.probes, actions, width)
        temporal = collect_history(self.probes, actions, width)
        coordinates = commands_from(static, actions) if static else None
        if coordinates is None or not temporal:
            return {}
        fitted, _ = models(temporal, static, resets, coordinates)
        result = {}
        for kind in ("instant", "action_history"):
            if kind not in fitted:
                continue
            transform, model, _ = fitted[kind]
            for index, effort in enumerate(EFFORTS):
                try:
                    policy = RecordedWindow(model, transform, actions, fallback, effort)
                except (np.linalg.LinAlgError, ValueError):
                    continue
                result[kind, index] = policy
        return result

    def bank(self):
        bank = super().bank()
        if self.arm == "frozen":
            return bank
        if self.windows is None:
            self.windows = self.from_probes()
        if not self.windows:
            return bank
        for kind in ("instant", "action_history"):
            selected = kind if self.arm == "history_portfolio" else "instant"
            for index in range(len(EFFORTS)):
                name = f"equilibrium_window_{kind}_{index}"
                policy = self.windows.get((selected, index), bank["compact"]) if self.arm != "matched_slots" else bank["compact"]
                bank[name] = self.feedback_options[name] = policy
        return bank


def compare(family, mode, draw):
    make = WORLDS[family]
    seed = f"reused-feedback-probes:{family}:{draw}"
    edit = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = edit + RECOVERY
    clock = edit + Random(f"independent-clock:{seed}").randint(EARLY, RECOVERY)
    for arm in ARMS:
        environment = make(family, mode, edit, f"training:{seed}")
        observer = PayoffObserver(environment)
        floor = environment.interface.fixed_retreat

        def factory(interface, model_seed, initial_floor, enable_feedback, method):
            return SharedProbeFit(interface, model_seed, initial_floor, enable_feedback, method, arm)

        try:
            with patch.object(learner, "AssignmentBank", side_effect=factory):
                record = learner.run(environment, f"learner:{seed}", environment.interface.early_exit_floor)
            if record["spent"] != TOTAL or record["blocked"]:
                raise ValueError("the proposal comparison exceeded its registered interaction or command budget")
        finally:
            environment.close()
        options, tickets, cycles = (record[k] for k in ("records", "tickets", "cycles"))
        initial, sampled, final = record["initial"], ticket_at(tickets, clock), ticket_at(tickets, cutoff)

        @cache
        def payout(key, law):
            if key is None:
                return floor
            current = options[key]
            native = expose_public(make(family, law, 0, f"evaluation:{seed}"))
            try:
                if window(current):
                    policy = DeadlineController(RecordedWindow.from_record(current["deadline"]))
                    if json.dumps(policy.record(), sort_keys=True) != json.dumps(current, sort_keys=True):
                        raise ValueError("the window feedback record did not round-trip")
                else:
                    policy = learner.restore(current, native.interface.horizon)
                world = CheckedTrials(native)
                values = [episode(world, world.spent + world.interface.horizon + 1, policy).returned for _ in range(ASSESSMENT_RESETS)]
                if native.blocked:
                    raise ValueError("a scored policy left the protected command interface")
                return mean(values)
            finally:
                native.close()

        initial_bank = cycles[0].get("bank", {}) if cycles else {}
        yield dict(family=family, regime=mode, draw=draw, arm=arm, edit=edit, clock=clock,
                   offered=sum(bool(window(options.get(key))) for key in initial_bank.values()),
                   initial_window=bool(window(options.get(initial))), clock_window=bool(window(options.get(sampled))),
                   final_window=bool(window(options.get(final))), clock_live=sampled is not None, final_live=final is not None,
                   paid_loss=any(p.reward < floor for p in observer.paid), initial_return=payout(initial, "stationary"),
                   clock_return=payout(sampled, mode), final_return=payout(final, mode))


def study(family, shard, output, smoke):
    modes = ("stationary",) if smoke else REGIMES
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for mode, draw in product(modes, draws) for row in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{k: sum(row[k] for row in group) for k in ("initial_window", "clock_window", "final_window", "paid_loss")},
                          **{k: mean(row[k] for row in group) for k in ("offered", "initial_return", "clock_return", "final_return")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "reused-feedback-probes.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
