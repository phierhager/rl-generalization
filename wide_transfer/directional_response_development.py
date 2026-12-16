"""Rank uncertain action effects by their consequences for remaining decisions."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.archive_companion_panel import TopSpinEpisodes
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.inverse_spatial_search import InverseSearch
from wide_transfer.local_replan_development import WORLDS as PRIOR_WORLDS
from wide_transfer.program_bank_development import checked
from wide_transfer.replanning_fit import ReplanningSpatial
from wide_transfer.replanning_panel import ReplanningEpisodes
from wide_transfer.spatial_fit import SpatialFit
from wide_transfer.stochastic_renewal import fresh_responses
from wide_transfer.verify_replanning import verify_replanning


WORLDS = {"cube": PRIOR_WORLDS["cube"], "maze": PRIOR_WORLDS["maze"], "top_spin": TopSpinEpisodes,
          "hungarian_rings": ReplanningEpisodes}
DRAWS = range(900240, 900246)
SHARDS = 2
MODES = ("uniform", "asymmetric", "uniform_tight", "asymmetric_tight")
ARMS = ("nominal", "effect_sensitive")
RESETS = 32


class ResponseEpisodes:
    """Replay fresh native resets under a fixed, unannounced command response law."""

    def __init__(self, family, mode, seed):
        self.family, self.seed = family, seed
        self.mode, _, deadline = mode.partition("_")
        self.spent = self.sequence = 0
        self.world = self.native("interface")
        self.interface = self.world.interface
        if deadline == "tight":
            self.interface = replace(self.interface, horizon=self.interface.horizon // 4)
        self.commands = tuple(sorted(set(self.interface.protected) - {self.interface.fallback}))

    def native(self, reset):
        return WORLDS[self.family](self.family, "stationary", 0, f"{self.seed}:{reset}")

    def reset(self):
        self.world.close()
        self.world = self.native(self.sequence)
        rng = Random(f"responses:{self.seed}:{self.sequence}")
        self.sequence += 1
        step = self.world.task.step

        def redirected(command, regime, active):
            if self.mode == "uniform":
                if rng.random() < 0.20:
                    command = rng.choice(self.commands)
            else:
                index = self.commands.index(command)
                if rng.random() < (0.40 if index % 2 else 0.03):
                    command = self.commands[(index + 1) % len(self.commands)]
            return step(command, regime, active)

        self.world.task.step = redirected
        self.spent += 1
        return self.world.reset()

    def step(self, action):
        self.spent += 1
        return self.world.step(action)

    def truncate(self):
        self.world.truncate()

    def close(self):
        self.world.close()


def observe(world, search, seed):
    actions = tuple(sorted(search.models))
    folds = fresh_responses(world, actions, search.shape, 4096, seed)
    observed = {}
    for command in actions:
        rows = (row for fold in folds for row in fold[command])
        labels = Counter()
        for before, after in rows:
            matching = []
            for action, model in search.models.items():
                forecast, valid = model.predict(before)
                if valid and np.array_equal(forecast, after):
                    matching.append(action)
            labels[tuple(matching)] += 1
        observed[command] = labels
    return observed


class EffectSearch(InverseSearch):
    def __init__(self, source, observed, sensitive):
        super().__init__(source)
        self.observed, self.sensitive = observed, sensitive
        self.comparisons = self.changed = 0

    def plan(self, initial, horizon):
        modal = super().plan(initial, horizon)
        if not modal:
            return ()
        if not self.sensitive or self.predecessors is None:
            return modal[:1]
        initial_route = self.predecessors.get(np.asarray(initial, dtype=np.uint64).tobytes())
        if not initial_route:
            return modal[:1]
        costs = {}
        for action, model in self.models.items():
            successor, valid = model.predict(initial.ravel())
            route = self.predecessors.get(np.asarray(successor, dtype=np.uint64).tobytes()) if valid else None
            costs[action] = min(horizon, len(route)) if route is not None else horizon
        ranking = {}
        for action, labels in self.observed.items():
            if labels and costs[action] < horizon:
                ranking[action] = sum(count * max((costs[label] for label in effects), default=horizon)
                                      for effects, count in labels.items()) / labels.total()
        improving = {action: cost for action, cost in ranking.items() if cost < len(initial_route)}
        if not improving:
            return modal[:1]
        proposed = min(improving, key=lambda action: (improving[action], costs[action], action != modal[0], action))
        self.comparisons += 1
        self.changed += proposed != modal[0]
        return (proposed,)


def assess(family, mode, seed, proposal, responses, arm):
    released = float(proposal.floor) if proposal is not None else 0.25
    if proposal is None:
        return dict(approved=False, value=released, released=released, decisions=0, changed=0)

    def controller(world):
        search = EffectSearch(proposal.search, responses, arm == "effect_sensitive")
        return DeadlineController(ReplanningSpatial(search, world.interface.horizon, world.interface.fallback, released))

    checking = ResponseEpisodes(family, mode, f"checking:{seed}")
    try:
        approved = checked(checking, controller(checking))
    finally:
        checking.close()
    evaluator = ResponseEpisodes(family, mode, f"evaluation:{seed}")
    try:
        policy = controller(evaluator)
        cap = evaluator.interface.horizon + 1
        value = mean(episode(evaluator, evaluator.spent + cap, policy).returned for _ in range(RESETS))
        search = policy.base.search
    finally:
        evaluator.close()
    return dict(approved=approved, value=value, released=value if approved else released,
                decisions=search.comparisons, changed=search.changed)


def case(family, draw):
    seed = f"directional-action-response:{family}:{draw}"
    training = WORLDS[family](family, "stationary", 0, f"training:{seed}")
    try:
        model = SpatialFit(training.interface, seed, training.interface.fixed_retreat, previous={})
        model.advance(training, BUDGET.fit, BUDGET.fit)
        proposal = model.bank().get("spatial")
        if proposal is not None and not InverseSearch(proposal.search).eligible:
            proposal = None
        fit_steps = training.spent
    finally:
        training.close()
    for mode in MODES:
        calibration = ResponseEpisodes(family, mode, f"calibration:{seed}")
        try:
            responses = observe(calibration, proposal.search, seed) if proposal is not None else {}
            calibration_steps = calibration.spent
        finally:
            calibration.close()
        observed = sum(labels.total() for labels in responses.values())
        unknown = sum(labels[()] for labels in responses.values())
        for arm in ARMS:
            yield dict(family=family, mode=mode, arm=arm, draw=draw, eligible=proposal is not None, fit_steps=fit_steps,
                       calibration_steps=calibration_steps, observed=observed, unknown=unknown,
                       **assess(family, mode, seed, proposal, responses, arm))


def develop(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    result = []
    for mode in MODES:
        for arm in ARMS:
            group = [row for row in rows if (row["mode"], row["arm"]) == (mode, arm)]
            result.append(dict(family=family, mode=mode, arm=arm, draws=len(group),
                               **{key: sum(row[key] for row in group) for key in ("eligible", "approved", "decisions", "changed")},
                               **{key: mean(row[key] for row in group) for key in ("observed", "unknown", "value", "released")}))
    write_csv(output / "directional-response.csv", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
