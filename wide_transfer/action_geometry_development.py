"""Compare feedback fit to discrete action labels and to observed effects of those actions."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_distillation_development import (REGIMES, RINGS, WORLDS, NearestFeedback, TwoReadouts,
                                                               assessment, sample, teacher)
from wide_transfer.program_bank_development import checked
from wide_transfer.public_readout_development import expose_public
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_replanning import verify_replanning


ARMS = ("nearest_label", "polynomial_label", "observed_effect", "shuffled_effect")
DRAWS = range(900560, 900566)
SHARDS = 3
PROBE_BUDGET = 2048
LABELS = 1024
LENGTH = 24
MAX_RANK = 8
CHECK_AGREEMENT = .75


def ridge(design, targets, penalty):
    if design.shape[0] < design.shape[1]:
        gram = design @ design.T
        return design.T @ np.linalg.solve(gram + penalty * np.eye(len(gram)), targets)
    gram = design.T @ design
    return np.linalg.solve(gram + penalty * np.eye(len(gram)), design.T @ targets)


def probe(world, seed):
    interface = world.interface
    actions = tuple(sorted((set(interface.deployment) & set(interface.protected)) - {interface.fallback}))
    chosen = Random(seed)
    horizon, fallback = interface.horizon, interface.fallback
    length = min(horizon - 1, LENGTH)
    rows = []
    for group in range(PROBE_BUDGET // (length + 2)):
        commands = tuple(chosen.choices(actions, k=length))
        trial = episode(world, PROBE_BUDGET, ContextPulse(commands, horizon, fallback))
        prior, current = trial.observation, trial.observation
        for _, action, outcome in trial.trace:
            if action == fallback:
                break
            rows.append((current, prior, outcome.observation, action, group % 3))
            prior, current = current, outcome.observation
    return actions, rows


def geometry(nearest, actions, transitions):
    present, history, following, chosen, folds = zip(*transitions, strict=True)
    before = nearest.readouts(present, history) / nearest.scale
    after = nearest.readouts(following, present) / nearest.scale
    width = before.shape[1] // 2
    # Extract effects on the next public view while controlling for the available history.
    labels = np.asarray(chosen)[:, None] == np.asarray(actions)
    design = np.column_stack((np.ones(len(before)), np.clip(before, -16, 16), labels))
    measured = np.clip(after[:, :width] - before[:, :width], -8, 8)
    fold = np.asarray(folds)
    first, second, check = (ridge(design[fold == key], measured[fold == key], 2.0)[-len(actions):] for key in (0, 1, 2))
    for offsets in (first, second, check):
        offsets -= offsets.mean(axis=0)
    product = first.T @ second
    scores, directions = np.linalg.eigh((product + product.T) / 2)
    count = int(np.sum(scores > max(1e-6, .01 * scores[-1])))
    proposed = min(count, MAX_RANK)
    basis = directions[:, len(scores) - proposed:]
    fit_effect, check_effect = (first + second) @ basis / 2, check @ basis
    agreement_by_direction = (fit_effect * check_effect).sum(axis=0) / np.maximum(
        np.linalg.norm(fit_effect, axis=0) * np.linalg.norm(check_effect, axis=0), 1e-12)
    retained = agreement_by_direction >= CHECK_AGREEMENT
    agreement = float(np.sum(first * second) / max(1e-12, np.linalg.norm(first) * np.linalg.norm(second)))
    return fit_effect[:, retained], proposed, int(retained.sum()), agreement


class PolynomialFeedback:
    representation = TwoReadouts()

    def __init__(self, nearest, samples):
        current, previous, actions, _ = zip(*samples, strict=True)
        self.nearest = nearest
        self.actions = np.unique(actions)
        visible = nearest.readouts(current, previous) / nearest.scale
        self.center = np.median(visible, axis=0)
        self.pairs = np.triu_indices(len(self.center))
        targets = np.asarray(actions)[:, None] == self.actions
        self.coefficients = ridge(self.features(visible), targets, 4.0)

    def features(self, visible):
        normalized = np.clip(visible - self.center, -4, 4)
        flat = np.ones((len(normalized), 1))
        quadratic = normalized[:, self.pairs[0]] * normalized[:, self.pairs[1]]
        return np.column_stack((flat, normalized, quadratic))

    def scores(self, context):
        readout = self.nearest.readouts((context[0],), (context[1],)) / self.nearest.scale
        return (self.features(readout) @ self.coefficients)[0]


class GeometryPolicy:
    representation = TwoReadouts()

    def __init__(self, fit, effects=None):
        self.fit, self.effects = fit, effects
        self.fallback = fit.nearest.fallback
        self.guards, self.table = {}, {}

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1:
            return self.fallback
        scores = self.fit.scores(context)
        choice = scores.argmax()
        if self.effects is not None and self.effects.shape[1]:
            probabilities = np.maximum(scores, 0)
            if probabilities.sum() > 0:
                forecast = (probabilities / probabilities.sum()) @ self.effects
                choice = np.square(self.effects - forecast).sum(axis=1).argmin()
        return int(self.fit.actions[choice])


def case(family, regime, draw):
    seed = f"public-action-geometry:{family}:{draw}"
    make = WORLDS[family]

    def source(stage):
        world = make(family, regime, 0, f"{stage}:{seed}")
        return world if family == RINGS else expose_public(world)

    training = source("labels")
    try:
        interface = training.interface
        samples, labelled_spent, resets = sample(training, teacher(training, family, regime), "labels", LABELS)
    finally:
        training.close()
    environment = source("probes")
    try:
        world = CheckedTrials(environment)
        actions, transitions = probe(world, f"commands:{seed}")
        physical_spent = world.spent
        if physical_spent > PROBE_BUDGET or environment.blocked:
            raise ValueError("effect fitting exceeded the shared protected budget")
    finally:
        environment.close()
    nearest = NearestFeedback(samples, interface.fallback, history=True)
    model = PolynomialFeedback(nearest, samples)
    effect_space, proposed, rank, agreement = geometry(nearest, actions, transitions)
    use = [actions.index(action) for action in model.actions]
    effects = effect_space[use]
    shuffled = list(range(len(use)))
    Random(f"effect-order:{seed}").shuffle(shuffled)
    if len(shuffled) > 1 and shuffled == list(range(len(shuffled))):
        shuffled = [*shuffled[1:], shuffled[0]]
    policies = (nearest, GeometryPolicy(model), GeometryPolicy(model, effects), GeometryPolicy(model, effects[shuffled]))
    for arm, policy in zip(ARMS, policies, strict=True):
        audit = source("audit")
        try:
            approved = checked(audit, DeadlineController(policy))
        finally:
            audit.close()
        evaluation = source("evaluation")
        try:
            value, native_agreement = assessment(evaluation, teacher(evaluation, family, regime), policy)
        finally:
            evaluation.close()
        yield dict(family=family, regime=regime, draw=draw, arm=arm, proposed=proposed, rank=rank, effect_agreement=agreement,
                   labelled_spent=labelled_spent, resets=resets, physical_spent=physical_spent, action_labels=len(use),
                   shuffle_changed=sum(index != order for index, order in enumerate(shuffled)),
                   approved=approved, agreement=native_agreement, value=value,
                   released=value if approved else interface.fixed_retreat)


def study(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for regime in REGIMES for row in case(family, regime, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    totals = []
    for regime in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if (row["regime"], row["arm"]) == (regime, arm)]
            totals.append(dict(family=family, regime=regime, arm=arm, draws=len(group),
                               approved=sum(row["approved"] for row in group),
                               **{field: mean(row[field] for row in group) for field in
                                  ("proposed", "rank", "effect_agreement", "labelled_spent", "resets", "physical_spent", "action_labels",
                                   "shuffle_changed", "agreement", "value", "released")}))
    write_csv(output / "action-geometry.csv", totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
