"""Test simple state-feedback probes with the declared numerical observation channels."""

import argparse
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.core import audit, episode, learn, select
from wide_transfer.develop import aligned_bank
from wide_transfer.panel import ExternalEpisodes
from wide_transfer.study import panel_lock


FAMILIES = ("mountain_car", "acrobot")
DRAWS = range(650000, 650024)
BUDGET = 16384
FIT = BUDGET // 2
SCREEN = BUDGET // 8
EVALUATION_EPISODES = 48


class NumericalEpisodes(ExternalEpisodes):
    def __init__(self, family, seed):
        super().__init__(family, "stationary", 0, seed)
        encode = self.task.encode
        self.previous = None
        self.vector = self.direction = None
        self.center = (self.task.space.low + self.task.space.high) / 2

        def capture(readout, regime, active):
            current = np.asarray(readout, dtype=float)
            self.direction = current - self.previous if self.previous is not None else np.zeros_like(current)
            self.vector = current - self.center
            self.previous = current.copy()
            return encode(readout, regime, active)

        self.task.encode = capture

    def reset(self):
        self.previous = None
        return super().reset()


@dataclass(frozen=True)
class SwitchRule:
    feature: int
    change: bool
    lower: int
    upper: int


class FeedbackController:
    representation = Representation()

    def __init__(self, environment, rule):
        self.environment, self.rule = environment, rule
        self.guards = {}

    def action(self, context, remaining, abort=False):
        if abort:
            return self.environment.interface.fallback
        values = self.environment.direction if self.rule.change else self.environment.vector
        return self.rule.upper if values[self.rule.feature] > 0 else self.rule.lower


def rule_bank(environment):
    actions = environment.task.actions
    if isinstance(actions[0], np.ndarray):
        # Test the opposite endpoints of each declared actuator axis.
        center = actions[0]
        pairs = []
        for axis in range(center.size):
            coordinate = [action.flat[axis] for action in actions]
            pairs.append((int(np.argmin(coordinate)), int(np.argmax(coordinate))))
    else:
        pairs = list(combinations(range(len(actions)), 2))
    rules = []
    for feature, change, (low, high), flip in product(range(environment.center.size), (False, True), pairs, (False, True)):
        rules.append(SwitchRule(feature, change, high if flip else low, low if flip else high))
    return rules


def discover(environment, seed):
    rules = rule_bank(environment)
    Random(seed).shuffle(rules)
    returns = {rule: [] for rule in rules}
    horizon = environment.interface.horizon
    turn = 0
    while environment.spent + horizon + 1 <= FIT:
        rule = rules[turn % len(rules)]
        trial = episode(environment, FIT, FeedbackController(environment, rule))
        returns[rule].append(trial.returned)
        turn += 1
    productive = [rule for rule, observed in returns.items() if any(value > 0 for value in observed)]
    ranked = sorted(productive, key=lambda rule: mean(returns[rule]), reverse=True)
    return ranked[:4], turn


def evaluate(family, seed, make, certified):
    validation = NumericalEpisodes(family, seed)
    try:
        candidate = make(validation)
        values = [episode(validation, validation.spent + validation.interface.horizon + 1, candidate).returned
                  for _ in range(EVALUATION_EPISODES)]
        value = mean(values)
        return value, sum(item > 0.25 for item in values), (value - 0.25) / 0.75 if certified else 0
    finally:
        validation.close()


def case(family, draw, method):
    seed = f"wide-transfer-feedback:{family}:{draw}"
    training = NumericalEpisodes(family, f"fit:{seed}")
    reference = Controller(Representation(), training.interface.fallback)
    try:
        baseline = episode(training, 2, reference).returned
        if method == "feedback":
            rules, tries = discover(training, f"choice:{seed}")
            options = {str(i): rule for i, rule in enumerate(rules)}
            discovered = bool(rules)
        else:
            learner, trials = learn(training, f"choice:{seed}", FIT, [baseline], ())
            options = aligned_bank(learner)
            tries = len(trials)
            discovered = any(trial.returned > baseline for trial in trials)
        fit_spent = training.spent
    finally:
        training.close()

    def build(environment, key):
        if key is None:
            return reference
        return FeedbackController(environment, options[key]) if method == "feedback" else options[key]

    experiment = NumericalEpisodes(family, f"screen-audit:{seed}")
    try:
        key, proof = None, {"bound": 0.0, "returns": []}
        if options:
            bank = {name: build(experiment, name) for name in options}
            key, _ = select(experiment, bank, SCREEN)
            proof = audit(experiment, bank[key], reference, BUDGET - fit_spent, 64, 1)
    finally:
        experiment.close()
    certified = proof["bound"] > 0
    value, successes, gain = evaluate(family, f"evaluation:{seed}", lambda env: build(env, key), certified)
    return dict(family=family, draw=draw, method=method, explored=tries, discovered=discovered,
                certified=certified, gain=gain, value=value, evaluation_successes=successes,
                audit_episodes=len(proof["returns"]))


def study(family, output):
    panel_lock()
    methods = ("model", "feedback")
    rows = [case(family, draw, method) for draw, method in product(DRAWS, methods)]
    summary = []
    for method in methods:
        group = [row for row in rows if row["method"] == method]
        summary.append(dict(family=family, method=method, draws=len(group),
                            discovery=sum(row["discovered"] for row in group),
                            certified=sum(row["certified"] for row in group), value=mean(row["value"] for row in group),
                            gain=mean(row["gain"] for row in group), audit_episodes=mean(row["audit_episodes"] for row in group)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "feedback.csv", summary)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.output)
