"""Learn task-relevant spatial readouts from successful transitions."""

import argparse
from collections import Counter, defaultdict
from math import log
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.experiment import UNINFORMATIVE
from online_study.learning import Controller, LearningState, PlanningModel, Representation
from wide_transfer.continual_panel import ContinualEpisodes
from wide_transfer.core import episode, select
from wide_transfer.develop import aligned_plan
from wide_transfer.encoding import category
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.envelope_panel import EnvelopeEpisodes
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.typed_portfolio import PortfolioFit


FAMILIES = ("babyai", "doorkey")
ARMS = ("typed", "relative_goal", "goal_and_neighborhood")
DRAWS = range(881000, 881016)


class SpatialReadouts:
    def __init__(self, family, seed, capture=False, projection=None):
        factory = ContinualEpisodes if family == "babyai" else EnvelopeEpisodes
        self.world = factory(family, "stationary", 0, seed)
        self.interface = self.world.interface
        self.logs, self.cache, self.projected = {}, {}, {}
        read = self.world.task.read

        def capture_readout(observation, regime, active):
            token = read(observation, regime, active)
            if not capture and projection is None:
                return token
            if token not in self.cache:
                lattice = np.asarray(observation["image"], dtype=np.int64)
                cells = lattice @ (1, 257, 66049)
                words = frozenset(observation["mission"].lower().split())
                self.cache[token] = cells, int(observation["direction"]), words
            readout = self.cache[token]
            if capture:
                self.trace.append(readout)
            if projection is None:
                return token
            if token not in self.projected:
                self.projected[token] = projection(readout)
            return self.projected[token]

        self.world.task.read = capture_readout

    @property
    def spent(self):
        return self.world.spent

    def reset(self):
        self.trace = self.logs[self.spent] = []
        return self.world.reset()

    def step(self, action):
        return self.world.step(action)

    def truncate(self):
        self.world.truncate()

    def close(self):
        self.world.close()


def examples(trials, world):
    folds = [[[], []], [[], []]]
    for index, trial in enumerate(trials):
        views = world.logs[trial.start]
        if len(views) < 2:
            continue
        success = trial.returned > world.interface.fixed_retreat
        fold = folds[index % len(folds)]
        if success:
            fold[1].append(views[-1])
        indices = np.linspace(0, len(views) - 1 - int(success), min(6, len(views) - int(success)), dtype=int)
        fold[0].extend(views[i] for i in indices)
    return folds


def scores(negative, positive, anchor):
    counts = [defaultdict(Counter), defaultdict(Counter)]
    for group, samples in zip(counts, (negative, positive), strict=True):
        for image, _, words in samples:
            tile = int(image[anchor])
            for word in (*words, ""):
                group[word][tile] += 1
    evidence = {}
    for word in counts[0].keys() & counts[1].keys():
        null, goal = (group[word] for group in counts)
        background, successes = sum(null.values()), sum(goal.values())
        if successes < 3:
            continue
        evidence[word] = {tile: log((count + 1) / (successes + 4)) - log((null[tile] + 1) / (background + 4))
                          for tile, count in goal.items() if count >= 2}
    return evidence


def tile_score(tile, words, evidence):
    common = evidence.get("", {}).get(tile, 0.0)
    adjusted = [evidence[word].get(tile, 0.0) - common for word in words if word in evidence]
    return common + (max(0.0, max(adjusted)) if adjusted else 0.0)


class GoalProjection:
    def __init__(self, folds):
        self.anchor, self.contrast = None, 0.0
        if min(len(fold[1]) for fold in folds) < 3:
            return
        for anchor in np.ndindex(folds[0][1][0][0].shape):
            gaps = []
            for training, validation in (folds, folds[::-1]):
                learned = scores(*training, anchor)
                values = [mean(tile_score(int(image[anchor]), words, learned) for image, _, words in group)
                          for group in validation]
                gaps.append(values[1] - values[0])
            if min(gaps) > self.contrast:
                self.anchor, self.contrast = anchor, min(gaps)
        if self.anchor is not None:
            self.evidence = scores([item for fold in folds for item in fold[0]],
                                   [item for fold in folds for item in fold[1]], self.anchor)

    def token(self, readout, neighborhood):
        if self.anchor is None:
            return 0
        cells, direction, words = readout
        ratings = {int(tile): tile_score(int(tile), words, self.evidence) for tile in np.unique(cells)}
        ax, ay = self.anchor
        matches = [(ratings[int(cells[x, y])], abs(x - ax) + abs(y - ay), x - ax, y - ay)
                   for x, y in np.ndindex(cells.shape) if ratings[int(cells[x, y])] > 0.60]
        goal = min(matches, key=lambda match: (-match[0], match[1]))[2:] if matches else ()
        local = cells[max(0, ax - 1):ax + 2, max(0, ay - 1):ay + 2].tolist() if neighborhood else ()
        return category((goal, direction, local))


def fit_projected(trials, world, projection, neighborhood):
    state = LearningState(world.interface, UNINFORMATIVE)
    state.fallback_returns.append(world.interface.fixed_retreat)
    cache = {}
    for trial in trials:
        tokens = []
        for readout in world.logs[trial.start]:
            key = id(readout)
            if key not in cache:
                cache[key] = projection.token(readout, neighborhood)
            tokens.append(cache[key])
        trace = [(remaining, action, result._replace(observation=tokens[i + 1]) if i + 1 < len(tokens) else result)
                 for i, (remaining, action, result) in enumerate(trial.trace)]
        state.learn(tokens[0], trace)
    model = PlanningModel(state.models[0], state)
    return DeadlineController(aligned_plan(model, 0.25)), len(model.contexts)


def case(family, draw):
    seed = f"goal-projection:{family}:{draw}"
    world = SpatialReadouts(family, f"training:{seed}", capture=True)
    reference = Controller(Representation(), world.interface.fallback)
    try:
        baseline = episode(world, 2, reference).returned
        fit = PortfolioFit(world.interface, seed, baseline)
        fit.advance(world, BUDGET.fit, effort=BUDGET.fit - world.spent)
        projection = GoalProjection(examples(fit.trials, world))
        typed = {name: DeadlineController(policy) for name, policy in fit.bank().items()}
        fitted = {arm: fit_projected(fit.trials, world, projection, arm == "goal_and_neighborhood")
                  for arm in ARMS[1:] if projection.anchor is not None}
    finally:
        world.close()
    for arm in ARMS:
        convert = None if arm == "typed" else lambda readout: projection.token(readout, arm == "goal_and_neighborhood")
        checking = SpatialReadouts(family, f"checking:{seed}", projection=convert)
        try:
            if arm == "typed":
                name, _ = select(checking, typed, BUDGET.screen)
                candidate = typed[name]
                states = len({context for context, _ in fit.state.models[0].rows})
            else:
                candidate, states = fitted.get(arm, (DeadlineController(reference), 0))
            proof = normalized_audit(checking, candidate, reference, 4096, 1, 0.0)
        finally:
            checking.close()
        validation = SpatialReadouts(family, f"validation:{seed}", projection=convert)
        try:
            horizon = validation.interface.horizon
            value = mean(episode(validation, validation.spent + horizon + 1, candidate).returned for _ in range(32))
        finally:
            validation.close()
        approved = proof["reason"] == "gain"
        yield dict(draw=draw, family=family, arm=arm, states=states, contrast=projection.contrast, approved=approved,
                   value=value, gain=(value - baseline) / (1 - baseline) if approved else 0.0)


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::2] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        summary.append(dict(family=family, arm=arm, draws=len(group), goal_models=sum(row["contrast"] > 0 for row in group),
                            approved=sum(row["approved"] for row in group), states=mean(row["states"] for row in group),
                            value=mean(row["value"] for row in group), gain=mean(row["gain"] for row in group)))
    write_csv(output / "spatial-goal.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
