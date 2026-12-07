"""Test whether controlled public responses reveal edits before protected returns do."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.action_geometry_development import ridge
from wide_transfer.core import episode
from wide_transfer.panel import REGIMES
from wide_transfer.public_readout_development import PublicVector, expose_public
from wide_transfer.sequential_ranks import SequentialRanks
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.spatial_search import view
from wide_transfer.support_timing_development import WORLDS as DISCLOSED
from wide_transfer.termination_proxy_development import LANDER, WORLDS as NUMERICAL
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_replanning import verify_replanning


WORLDS = {**DISCLOSED, LANDER: NUMERICAL[LANDER]}
ARMS = ("reset_readout", "pooled_response", "conditioned_response", "probe_return", "reset_or_conditioned")
DRAWS = range(900660, 900668)
SHARDS = 4
TRAIN_BATCHES = 16
CALIBRATION_BATCHES = 32
LAUNCH = 8192
EDIT = (3073, 4095)
TIMELY = 1024


@dataclass(frozen=True)
class Batch:
    resets: tuple
    responses: tuple
    returned: tuple


def sample(world, actions, generator, limit):
    resets, responses, returns = [], [], []
    interface = world.interface
    choices = list(actions)
    generator.shuffle(choices)
    for command in choices:
        preceding = generator.choices(actions, k=generator.randrange(3))
        path = (*preceding, command)
        trial = episode(world, limit, ContextPulse(path, interface.horizon, interface.fallback))
        resets.append(trial.observation)
        returns.append(trial.returned)
        if len(trial.trace) >= len(path):
            index = len(path) - 1
            earlier = trial.observation if index == 0 else trial.trace[index - 1][2].observation
            _, actual, outcome = trial.trace[index]
            if actual == command:
                responses.append((command, earlier, outcome.observation))
    return Batch(tuple(resets), tuple(responses), tuple(returns))


class PublicFeatures:
    def __init__(self, tokens):
        self.numerical = isinstance(tokens[0], PublicVector)
        if self.numerical:
            data = self.vector(tokens)
            low, self.center, high = np.quantile(data, (.10, .50, .90), axis=0)
            self.scale = np.maximum(high - low, .025)
        else:
            shapes = {board.shape if (board := view(token)) is not None else None for token in tokens}
            self.shape = shapes.pop() if len(shapes) == 1 else None
            if self.shape is None:
                self.categories = {token: index for index, token in enumerate(sorted(set(tokens), key=repr)[:128])}
            else:
                self.levels = np.unique([view(token) for token in tokens])
            self.center, self.scale = 0, 1

    def vector(self, tokens):
        if self.numerical:
            return np.asarray([token.public[:len(token.public) // 2] for token in tokens])
        if self.shape is None:
            unknown = len(self.categories)
            indices = [self.categories.get(token, unknown) for token in tokens]
            return np.eye(unknown + 1)[indices]
        boards = [view(token) for token in tokens]
        matches = [board is not None and board.shape == self.shape for board in boards]
        missing = np.zeros(int(np.prod(self.shape)), dtype=self.levels.dtype)
        labels = np.asarray([board.ravel() if valid else missing for board, valid in zip(boards, matches, strict=True)])
        seen = labels[..., None] == self.levels
        seen[~np.asarray(matches)] = False
        fields = np.concatenate((seen, ~seen.any(axis=-1, keepdims=True)), axis=-1)
        return fields.reshape(len(labels), -1).astype(float)

    def __call__(self, tokens):
        return np.clip((self.vector(tokens) - self.center) / self.scale, -8, 8)


class ResponseScores:
    def __init__(self, batches, actions):
        all_resets = [obs for batch in batches for obs in batch.resets]
        records = [example for batch in batches for example in batch.responses]
        if not records:
            raise ValueError("the common probe produced no actionable pair")
        self.features = PublicFeatures([*all_resets, *(token for _, x, y in records for token in (x, y))])
        self.reset_average = self.features(all_resets).mean(axis=0)
        commands, design, change = self.unpack(records)
        self.shared = ridge(design, change, 4.0)
        residual = change - design @ self.shared
        self.responses = {}
        for action in actions:
            relevant = commands == action
            if relevant.sum() >= 3:
                self.responses[action] = ridge(design[relevant], residual[relevant], 4.0)

    def unpack(self, records):
        actions, before, after = zip(*records, strict=True)
        values = self.features(before)
        design = np.column_stack((np.ones(len(values)), values))
        return np.asarray(actions), design, self.features(after) - values

    def score(self, batch):
        novelty = float(np.abs(self.features(batch.resets).mean(axis=0) - self.reset_average).mean())
        if not batch.responses:
            return novelty, 0.0, 0.0, 1 - mean(batch.returned)
        actions, design, change = self.unpack(batch.responses)
        pooled = change - design @ self.shared
        conditional = pooled.copy()
        for command, estimate in self.responses.items():
            chosen = actions == command
            conditional[chosen] -= design[chosen] @ estimate
        return novelty, float(np.abs(pooled).mean()), float(np.abs(conditional).mean()), 1 - mean(batch.returned)


def case(family, regime, draw):
    factory = WORLDS[family]
    seed = f"protected-drift:{family}:{draw}"
    switch = Random(f"edit:{seed}").randint(*EDIT)

    def source(mode, offset, stage):
        environment = factory(family, mode, offset, f"{stage}:{seed}")
        return expose_public(environment) if environment.interface.features else environment

    model_world = source("stationary", 0, "calibration")
    try:
        world = CheckedTrials(model_world)
        model, baseline, actions, cap = calibrate(world, seed)
        if model_world.blocked:
            raise ValueError("protected monitor calibration used a prohibited action")
        cost = world.spent
    finally:
        model_world.close()

    environment = source(regime, switch, "deployment")
    first, batches = [None] * len(ARMS), 0
    try:
        world = CheckedTrials(environment)
        monitors = [SequentialRanks(f"score-{index}:{seed}", column)
                    for index, column in enumerate(zip(*baseline, strict=True))]
        rng = Random(f"pulses-testing:{seed}")
        while world.spent + cap <= LAUNCH:
            scores = model.score(sample(world, actions, rng, world.spent + cap))
            batches += 1
            wealth = [monitor.observe(score) for monitor, score in zip(monitors, scores, strict=True)]
            for index, evidence in enumerate(wealth):
                if first[index] is None and evidence >= 20:
                    first[index] = world.spent
            if first[-1] is None and max(wealth[0], wealth[2]) >= 40:
                first[-1] = world.spent
        if environment.blocked:
            raise ValueError("the monitor left its protected probe interface")
        mixed = environment.mixed_start is not None if regime != "stationary" else False
        spent = world.spent
    finally:
        environment.close()
    for arm, alarm in zip(ARMS, first, strict=True):
        signal = alarm is not None
        after = signal and regime != "stationary" and alarm > switch
        yield dict(family=family, regime=regime, draw=draw, arm=arm, alarm=alarm, switch=switch, spent=spent,
                   trial_batches=batches, calibration_cost=cost, mid_episode=mixed, detected=after,
                   false_alarm=signal and not after, early=after and alarm - switch <= TIMELY,
                   latency=alarm - switch if after else None)


def actions_to_probe(interface):
    allowed = set(interface.protected) & set(interface.deployment)
    return tuple(sorted(allowed - {interface.fallback}))


def calibrate(world, seed):
    actions = actions_to_probe(world.interface)
    cap = 5 * len(actions)
    generator = Random(f"pulses-calibration:{seed}")
    transcript = [sample(world, actions, generator, world.spent + cap)
                  for _ in range(TRAIN_BATCHES + CALIBRATION_BATCHES)]
    model = ResponseScores(transcript[:TRAIN_BATCHES], actions)
    baseline = [model.score(batch) for batch in transcript[TRAIN_BATCHES:]]
    return model, baseline, actions, cap


def study(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for regime in REGIMES for row in case(family, regime, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for regime in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if (row["regime"], row["arm"]) == (regime, arm)]
            delay = [row["latency"] for row in group if row["latency"] is not None]
            cells.append(dict(family=family, regime=regime, arm=arm, draws=len(group), latency=mean(delay) if delay else None,
                              **{field: sum(row[field] for row in group) for field in ("mid_episode", "detected", "false_alarm", "early")},
                              **{field: mean(row[field] for row in group) for field in ("spent", "calibration_cost", "trial_batches")}))
    write_csv(output / "protected-monitor.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
