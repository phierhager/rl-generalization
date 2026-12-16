"""Test action-value predictions shared across independently checked command meanings."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import available_feedback_study, knapsack_available_study, partial_repair_study
from wide_transfer.action_geometry_development import ridge
from wide_transfer.availability_composition_development import eligible_commands
from wide_transfer.availability_structure_development import fields
from wide_transfer.certified_available_feedback import PROPOSAL, AvailableMemory, AvailableMemoryFit
from wide_transfer.core import select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.viability_discovery_development import public, score


STUDIES = {"graph_coloring": partial_repair_study, "knapsack": knapsack_available_study,
           "connector": available_feedback_study}
ARMS = ("availability_memory", "aligned_fields", "shuffled_fields")
REGIMES = ("stationary", "observation", "dynamics")
FIT_LIMIT = 2 * BUDGET.fit
DRAWS = range(1053400, 1053408)
SMOKE_DRAW = 1053420
SHARDS = 4
MINIMUM = 32


class SharedReturn:
    """Fit a single predictor to features aligned by the checked availability block."""

    def __init__(self, base, horizon, trials, seed, shuffle):
        self.base, self.horizon = base, horizon
        self.size = len(base.actions)
        self.block, match = max(base.models, key=lambda pair: (pair[1].allowed.sum(axis=1) == 1).sum())
        self.identified = np.flatnonzero(match.allowed.sum(axis=1) == 1)
        self.columns = match.indices.copy()
        if shuffle:
            self.columns[self.identified] = Random(f"pooled-columns:{seed}").sample(list(self.columns[self.identified]),
                                                                                        len(self.identified))
        self.models, self.lifts = [], []
        if len(self.identified) < 4:
            return
        split = set(Random(f"held-command:{seed}").sample(list(self.identified), len(self.identified) // 2))
        indices = {action: i for i, action in enumerate(base.actions)}
        samples = []
        for episode, trial in enumerate(trials):
            observation = trial.observation
            for remaining, action, outcome in trial.trace:
                i = indices.get(action)
                if i is not None and remaining > 1 and i in self.identified:
                    available = eligible_commands(base.models, observation, self.size)
                    design = self.design(observation, remaining, available)
                    if available[i] and design is not None:
                        samples.append((episode, i in split, remaining, design[i], trial.returned))
                observation = outcome.observation
        for fold in (0, 1):
            train = [r for r in samples if r[0] % 2 == fold and r[1] == bool(fold)]
            check = [r for r in samples if r[0] % 2 != fold and r[1] != bool(fold)]
            if any(len({r[0] for r in group}) < MINIMUM for group in (train, check)):
                break
            x, y = np.asarray([r[3] for r in train]), np.asarray([r[4] for r in train])
            low, center, high = np.percentile(x, (10, 50, 90), axis=0)
            scale = np.maximum(high - low, .025)
            x = self.standardize(x, center, scale)
            coef = ridge(x, y, 4.0)
            forecast = self.predict(np.asarray([r[3] for r in check]), (center, scale, coef))
            means = {age: mean(r[4] for r in train if r[2] == age) for age in {r[2] for r in train}}
            values = np.asarray([r[4] for r in check])
            baseline = np.asarray([means.get(r[2], float(y.mean())) for r in check])
            lift = float((np.square(baseline - values) - np.square(forecast - values)).mean())
            self.lifts.append(lift)
            if lift <= 0:
                break
            self.models.append((center, scale, coef))

    @staticmethod
    def standardize(x, center, scale):
        scaled = np.clip((x - center) / scale, -4, 4)
        return np.column_stack((np.ones(len(scaled)), scaled))

    def predict(self, x, model):
        center, scale, coef = model
        return np.clip(self.standardize(x, center, scale) @ coef, self.base.floor, 1)

    def design(self, observation, remaining, eligible):
        data = np.asarray(fields(observation), dtype=float)
        start = self.block.start % self.size
        end = start + (len(data) - start) // self.size * self.size
        if end <= start or not np.isfinite(data).all():
            return None
        groups = data[start:end].reshape(-1, self.size)
        local = groups[:, self.columns].T
        common = np.tile(np.r_[remaining / self.horizon, eligible.mean(), groups.mean(axis=1)], (self.size, 1))
        return np.column_stack((local, common))

    def choose(self, observation, remaining, proposed):
        if len(self.models) != 2:
            return proposed
        available = eligible_commands(self.base.models, observation, self.size)
        choices = self.identified[available[self.identified]]
        proposed_idx = np.flatnonzero(self.base.actions == proposed)
        design = self.design(observation, remaining, available)
        if len(choices) < 2 or len(proposed_idx) != 1 or proposed_idx[0] not in choices or design is None:
            return proposed
        if design.shape[1] != len(self.models[0][0]):
            return proposed
        forecasts = [self.predict(design[choices], model) for model in self.models]
        agreed = [int(values.argmax()) for values in forecasts]
        original = int(np.flatnonzero(choices == proposed_idx[0])[0])
        if agreed[0] != agreed[1] or any(values[agreed[0]] <= values[original] for values in forecasts):
            return proposed
        return int(self.base.actions[choices[agreed[0]]])


class RankedAvailability(AvailableMemory):
    def __init__(self, base, scoring):
        super().__init__(base.actions, base.fallback, base.models, base.memory, base.seed, base.floor)
        self.scoring = scoring
        self.changed = 0

    def action(self, context, remaining, abort=False):
        proposed = super().action(context, remaining, abort)
        if proposed == self.fallback:
            return proposed
        chosen = self.scoring.choose(context[0], remaining, proposed)
        if chosen != proposed:
            self.guards.clear()
            self.guards[context, chosen] = self.expected
            self.changed += 1
        return chosen


def case(family, mode, draw):
    make = STUDIES[family].PANEL.construct
    seed = f"held-command-value:{family}:{draw}"
    world = public(make, family, mode, f"fit:{seed}")
    try:
        floor, horizon = world.interface.fixed_retreat, world.interface.horizon
        fit = AvailableMemoryFit(world.interface, seed, floor, previous={}, archives={})
        fit.advance(CheckedTrials(world), FIT_LIMIT, FIT_LIMIT)
        bank = {name: DeadlineController(policy) for name, policy in fit.bank().items()}
        available = bank[PROPOSAL].base if PROPOSAL in bank else None
        digest = probe_digest(fit.trials)
        if world.spent != FIT_LIMIT or world.blocked:
            raise ValueError("the shared policy fit left the protected action or time budget")
    finally:
        world.close()
    for arm in ARMS:
        proposals = bank.copy()
        ranking = SharedReturn(available, horizon, fit.trials, seed, arm == "shuffled_fields") if available and arm != ARMS[0] else None
        if ranking is not None and len(ranking.models) == 2:
            proposals[PROPOSAL] = DeadlineController(RankedAvailability(available, ranking))
        screen = public(make, family, mode, f"screen:{seed}")
        try:
            chosen, _ = select(CheckedTrials(screen), proposals, BUDGET.screen)
        finally:
            screen.close()
        controller = proposals[chosen]
        value, approved = score(make, family, mode, seed, controller)
        yield dict(family=family, regime=mode, draw=draw, arm=arm, shared_fit=digest, available=available is not None,
                   held_command_check=ranking is not None and len(ranking.models) == 2,
                   minimum_validation_lift=min(ranking.lifts) if ranking is not None and ranking.lifts else None,
                   selected=chosen, approved=approved, changed=getattr(controller.base, "changed", 0),
                   released=value if approved else floor, assessed=value)


def study(family, shard, output, smoke):
    STUDIES[family].lock()
    modes = ("stationary",) if smoke else REGIMES
    draws = (SMOKE_DRAW,) if smoke else DRAWS[shard::SHARDS]
    rows = [r for draw, mode in product(draws, modes) for r in case(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{k: sum(r[k] for r in group) for k in ("available", "held_command_check", "approved", "changed")},
                          **{k: mean(r[k] for r in group) for k in ("released", "assessed")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "held-command-value.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=STUDIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    study(args.family, args.shard, args.output, args.smoke)
