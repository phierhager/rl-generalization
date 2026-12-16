"""Test fresh identification of numerical action effects within each episode."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.continual_panel import ContinualEpisodes
from wide_transfer.core import episode, select
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.envelope_panel import EnvelopeEpisodes
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.typed_portfolio import PortfolioFit


FAMILIES = ("point_mass", "ball_in_cup")
ARMS = ("typed", "offline_responses", "online_responses", "validated_responses")
DRAWS = range(860000, 860016)
PULSE = 3


class NumericalEpisodes:
    def __init__(self, family, seed, capture=False):
        factory = ContinualEpisodes if family == "point_mass" else EnvelopeEpisodes
        self.world = factory(family, "stationary", 0, seed)
        self.interface = self.world.interface
        self.capture, self.logs = capture, {}
        read = self.world.task.read

        def capture_readout(observation, regime, active):
            self.current = np.concatenate([np.asarray(value).ravel() for value in observation.values()])
            if self.capture:
                self.trace.append(self.current)
            return read(observation, regime, active)

        self.world.task.read = capture_readout

    @property
    def spent(self):
        return self.world.spent

    def reset(self):
        if self.capture:
            self.trace = self.logs[self.spent] = []
        return self.world.reset()

    def step(self, action):
        return self.world.step(action)

    def truncate(self):
        self.world.truncate()

    def close(self):
        self.world.close()


class ResponseFit:
    def __init__(self, trials, world):
        baseline = world.interface.fixed_retreat
        observations = [value for trace in world.logs.values() for value in trace]
        quantiles = np.quantile(observations, (0.10, 0.50, 0.90), axis=0)
        self.center = quantiles[1]
        self.scale = np.maximum(quantiles[2] - quantiles[0], 0.025)
        goals, changes = [], {action: [] for pair in world.interface.feedback_pairs for action in pair}
        for trial in trials:
            readouts = world.logs[trial.start]
            for index, (_, action, outcome) in enumerate(trial.trace):
                if action in changes:
                    before, after = readouts[index:index + 2]
                    changes[action].append((after - before) / self.scale)
                if outcome.done and outcome.reward > baseline:
                    goals.append(self.encode(readouts[index + 1]))
        self.goal = np.mean(goals, axis=0) if goals else None
        positive = np.asarray(goals)
        self.weight = 1 / (0.1 + positive.var(axis=0)) if len(goals) else None
        self.effect = {action: np.mean(samples, axis=0) for action, samples in changes.items() if samples}

    def encode(self, observation):
        return (observation - self.center) / self.scale


class EpisodeResponsePolicy:
    representation = Representation()

    def __init__(self, world, fit, mode):
        self.world, self.fit, self.mode = world, fit, mode
        self.fallback = world.interface.fallback
        self.probes = tuple(action for pair in world.interface.feedback_pairs for action in pair)
        self.guards, self.table = {}, {}

    def action(self, context, remaining, abort=False):
        if remaining == 1 or abort or self.fit.goal is None:
            return self.fallback
        state = self.fit.encode(self.world.current)
        if remaining == self.world.interface.horizon:
            self.previous = self.start = state
            self.previous_action, self.left, self.disagreements = None, 0, 0
            self.effects = dict(self.fit.effect) if self.mode == "offline_responses" else {}
            self.pending = list(self.probes) if self.mode != "offline_responses" else []
        speed = state - self.previous
        self.previous = state
        if self.left:
            self.left -= 1
            return self.previous_action
        if self.previous_action is not None:
            observed = (state - self.start) / PULSE
            predicted = self.effects.get(self.previous_action)
            if self.mode == "validated_responses" and predicted is not None and not self.pending:
                if np.dot(observed * self.fit.weight, predicted) < 0:
                    self.disagreements += 1
                else:
                    self.disagreements = 0
            if self.mode != "offline_responses":
                self.effects[self.previous_action] = observed if predicted is None else (observed + predicted) / 2
        if self.disagreements >= 2:
            return self.fallback
        if self.pending:
            selected = self.pending.pop(0)
        elif self.effects:
            desired = 0.4 * (self.fit.goal - state) - speed
            selected = min(self.effects, key=lambda a: np.sum(self.fit.weight * (desired - PULSE * self.effects[a]) ** 2))
        else:
            return self.fallback
        self.previous_action, self.start, self.left = selected, state, PULSE - 1
        return selected


def case(family, draw):
    seed = f"episode-response:{family}:{draw}"
    world = NumericalEpisodes(family, f"training:{seed}", capture=True)
    reference = Controller(Representation(), world.interface.fallback)
    try:
        baseline = episode(world, 2, reference).returned
        fit = PortfolioFit(world.interface, seed, baseline)
        fit.advance(world, BUDGET.fit, effort=BUDGET.fit - world.spent)
        typed = {name: DeadlineController(policy) for name, policy in fit.bank().items()}
        numeric = ResponseFit(fit.trials, world)
    finally:
        world.close()
    for arm in ARMS:
        checking = NumericalEpisodes(family, f"checking:{seed}")
        try:
            if arm == "typed":
                choice, _ = select(checking, typed, BUDGET.screen)
                candidate = typed[choice]
            else:
                candidate = DeadlineController(EpisodeResponsePolicy(checking, numeric, arm))
            proof = normalized_audit(checking, candidate, reference, 4096, 1, 0.0)
        finally:
            checking.close()
        evaluation = NumericalEpisodes(family, f"evaluation:{seed}")
        try:
            if arm != "typed":
                candidate = DeadlineController(EpisodeResponsePolicy(evaluation, numeric, arm))
            horizon = evaluation.interface.horizon
            value = mean(episode(evaluation, evaluation.spent + horizon + 1, candidate).returned for _ in range(32))
        finally:
            evaluation.close()
        approved = proof["reason"] == "gain"
        yield dict(draw=draw, family=family, arm=arm, discovery=numeric.goal is not None, approved=approved, value=value,
                   gain=(value - baseline) / (1 - baseline) if approved else 0.0)


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::2] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        summary.append(dict(family=family, arm=arm, draws=len(group), discovery=sum(r["discovery"] for r in group),
                            approved=sum(r["approved"] for r in group), value=mean(r["value"] for r in group),
                            gain=mean(r["gain"] for r in group)))
    write_csv(output / "episode-response.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
