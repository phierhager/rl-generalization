"""Compare feedback and clock-based policy search before a sparse reward is found."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Representation
from wide_transfer.core import episode, select
from wide_transfer.discovery_scaling_development import REGIMES, WORLDS
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.public_readout_development import assess, expose_public
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_archive import verify_archive
from wide_transfer.verify_replanning import verify_replanning


ARMS = ("ordinary", "clock_archive", "feedback_random", "feedback_archive")
DRAWS = range(900760, 900768)
SHARDS = 4
FIT_BUDGET = 32768
DWELL = 4
DESCRIPTOR_WIDTH = 3


def trajectory(trial, fallback):
    return np.asarray([trial.observation.public, *(outcome.observation.public for _, action, outcome in trial.trace
                                                   if action != fallback)])


class Readout:
    def __init__(self, history):
        samples = np.concatenate(history)
        lower, self.center, upper = np.quantile(samples, (0.10, 0.50, 0.90), axis=0)
        self.scale = np.maximum(upper - lower, 0.025)
        self.width = len(self.center)
        endpoints = self.encode(np.asarray([path[-1] for path in history]))
        starts = self.encode(np.asarray([path[0] for path in history]))
        _, _, vectors = np.linalg.svd(endpoints - starts, full_matrices=False)
        self.axes = vectors[:DESCRIPTOR_WIDTH].T
        self.edges = np.quantile(endpoints @ self.axes, (0.25, 0.50, 0.75), axis=0)

    def encode(self, state):
        return np.clip((state - self.center) / self.scale, -4.0, 4.0)

    def cell(self, path):
        endpoint = self.encode(path[-1]) @ self.axes
        return tuple(int(bin_) for bin_ in (endpoint[None] > self.edges).sum(axis=0))


@dataclass(frozen=True)
class Parameters:
    weights: np.ndarray
    anchor: int


class ScoreController:
    representation = Representation()

    def __init__(self, actions, fallback, horizon, readout, params, template=None):
        self.actions, self.fallback, self.horizon = actions, fallback, horizon
        self.readout, self.params, self.template = readout, params, template
        self.guards, self.table = {}, {}

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1:
            return self.fallback
        elapsed = self.horizon - remaining
        if elapsed % DWELL == 0:
            state = context[0].public if self.template is None else self.template[min(elapsed, len(self.template) - 1)]
            progress = elapsed / self.horizon
            features = np.r_[1.0, progress, self.readout.encode(state)]
            self.current = self.actions[int((self.params.weights @ features).argmax())]
        return self.current


class Search:
    def __init__(self, actions, fallback, horizon, history, draw, arm):
        self.actions, self.fallback, self.horizon = actions, fallback, horizon
        self.history, self.arm = history, arm
        self.readout = Readout(history)
        self.rng = np.random.default_rng(draw)
        self.visits, self.archive, self.best = Counter(), {}, None
        self.shape = (len(actions), self.readout.width + 2)

    def parameters(self, index):
        weights = self.rng.standard_normal(self.shape)
        anchor = int(self.rng.integers(len(self.history)))
        if self.arm != "feedback_random" and self.archive and index % 4:
            cells = tuple(self.archive)
            likelihood = np.asarray([1 / np.sqrt(self.visits[cell]) for cell in cells])
            parent, _ = self.archive[cells[self.rng.choice(len(cells), p=likelihood / likelihood.sum())]]
            return Parameters(parent.weights + 0.20 * weights / np.sqrt(self.shape[1]), parent.anchor)
        return Parameters(weights / np.sqrt(self.shape[1]), anchor)

    def controller(self, params):
        template = self.history[params.anchor] if self.arm == "clock_archive" else None
        return DeadlineController(ScoreController(self.actions, self.fallback, self.horizon, self.readout, params, template))

    def remember(self, params, path, returned):
        cell = self.readout.cell(path)
        self.visits[cell] += 1
        found = self.archive.get(cell)
        if found is None or returned > found[1]:
            self.archive[cell] = params, returned
        if self.best is None or returned > self.best[1]:
            self.best = params, returned


def case(family, regime, draw):
    make = WORLDS[family]
    seed = f"feedback-discovery:{family}:{draw}"
    shared = None
    for arm in ARMS:
        environment = expose_public(make(family, regime, 0, f"training:{seed}"))
        try:
            world = CheckedTrials(environment)
            interface = world.interface
            horizon, floor, fallback = interface.horizon, interface.fixed_retreat, interface.fallback
            actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {fallback}))
            fit = ReplanningFit(interface, f"learner:{seed}", floor, previous={}, archives={})
            fit.advance(world, BUDGET.fit, BUDGET.fit)
            digest = probe_digest(fit.trials)
            if shared is not None and shared != digest:
                raise ValueError("the matched feedback searches started from different experience")
            shared = digest
            boundary = len(fit.trials)
            search = None
            probe_rewards, opportunities = 0, 0
            if arm != "ordinary":
                samples = [trajectory(trial, fallback) for trial in fit.trials]
                search = Search(actions, fallback, horizon, samples, draw, arm)
                opportunities = (FIT_BUDGET - world.spent) // (horizon + 1)
                for index in range(opportunities):
                    parameters = search.parameters(index)
                    trial = episode(world, FIT_BUDGET, search.controller(parameters))
                    learn_trial(fit, trial, fallback)
                    search.remember(parameters, trajectory(trial, fallback), trial.returned)
                    probe_rewards += trial.returned > floor
            fit.advance(world, FIT_BUDGET, FIT_BUDGET - world.spent)
            bank = build_bank(fit)
            bank["explored_feedback"] = (search.controller(search.best[0]) if search is not None and search.best[1] > floor
                                         else bank["compact"])
            if world.spent != FIT_BUDGET or environment.blocked:
                raise ValueError("feedback discovery exceeded its protected interaction or action budget")
        finally:
            environment.close()

        screen = expose_public(make(family, regime, 0, f"screening:{seed}"))
        try:
            choice, _ = select(CheckedTrials(screen), bank, BUDGET.screen)
        finally:
            screen.close()
        value, _, approved, _ = assess(make, family, regime, seed, bank[choice])
        paid = [trial for trial in fit.trials if trial.returned > floor]
        first = paid[0].start + len(paid[0].trace) + 1 if paid else None
        yield dict(family=family, regime=regime, draw=draw, arm=arm, common_hash=shared, first_reward=first,
                   common_rewards=sum(trial.returned > floor for trial in fit.trials[:boundary]), search_trials=opportunities,
                   search_rewards=probe_rewards, distinct_cells=len(search.archive) if search is not None else 0,
                   approved=approved, choice=choice, value=value, released=value if approved else floor)


def study(family, shard, output):
    verify_replanning()
    verify_archive()
    rows = [row for draw in DRAWS[shard::SHARDS] for regime in REGIMES for row in case(family, regime, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for regime in REGIMES:
        for arm in ARMS:
            results = [r for r in rows if (r["regime"], r["arm"]) == (regime, arm)]
            cells.append(dict(family=family, regime=regime, arm=arm, draws=len(results),
                              discovered=sum(r["first_reward"] is not None for r in results), approved=sum(r["approved"] for r in results),
                              **{field: mean(r[field] for r in results) for field in
                                 ("common_rewards", "search_trials", "search_rewards", "distinct_cells", "value", "released")}))
    write_csv(output / "feedback-discovery.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
