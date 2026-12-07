"""Test learned terminal directions as evidence for comparing program launch states."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.continuation_development import protected_data, scales
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.numeric_goal_development import projected_metric
from wide_transfer.program_bank_development import ResetChoice, WORLDS, checked


ARMS = ("public_distance", "terminal_directions")
DRAWS = range(899910, 899918)
SHARDS = 2
EVALUATION_RESETS = 32


def estimate_metric(histories, rewards, baseline, scale):
    background, terminals = ([], []), ([], [])
    for episode_index, (observations, reward) in enumerate(zip(histories, rewards, strict=True)):
        fold = episode_index % 2
        recorded = np.asarray(observations) / scale
        background[fold].extend(recorded[:-1])
        if reward > baseline:
            terminals[fold].append(recorded[-1])
    if not all(background) or not all(terminals):
        return None, 0
    center = np.mean(terminals[0] + terminals[1], axis=0)
    weights, dimension = projected_metric(
        tuple(map(np.asarray, background)), tuple(map(np.asarray, terminals)), center
    )
    if weights is None:
        return None, 0
    return np.eye(len(scale)) + (len(scale) / weights.trace()) * weights, dimension


class DirectionChoice(ResetChoice):
    def __init__(self, world, paths, starts, successes, scale, metric):
        super().__init__(world, paths, starts, successes, scale)
        self.metric = metric

    def choice(self, observation):
        if self.metric is None:
            return super().choice(observation)
        difference = (self.starts[self.successes] - observation) / self.scale
        costs = np.einsum("ni,ij,nj->n", difference, self.metric, difference)
        return int(self.successes[costs.argmin()])


def case(family, draw):
    factory = WORLDS[family]
    seed = f"program-terminal-directions:{family}:{draw}"
    training = factory(family, f"training:{seed}", capture=True)
    try:
        baseline = training.interface.fixed_retreat
        paths, starts, rewards, _, visited = protected_data(training, seed)
        scale = scales(visited)
        metric, dimensions = estimate_metric(training.logs.values(), rewards, baseline, scale)
        spent = training.spent
    finally:
        training.close()
    successes = np.flatnonzero(rewards > baseline)

    def candidate(world, arm):
        chosen_metric = metric if arm == "terminal_directions" else None
        return DeadlineController(DirectionChoice(world, paths, starts, successes, scale, chosen_metric))

    rows, paired_starts, ordinary_choices = [], None, None
    for arm in ARMS:
        audit = factory(family, f"audit:{seed}")
        try:
            admitted = checked(audit, candidate(audit, arm))
        finally:
            audit.close()
        evaluation = factory(family, f"evaluation:{seed}", capture=True)
        try:
            controller = candidate(evaluation, arm)
            cap = evaluation.interface.horizon + 1
            trials = [episode(evaluation, evaluation.spent + cap, controller) for _ in range(EVALUATION_RESETS)]
            resets = np.asarray([evaluation.logs[trial.start][0] for trial in trials])
            choices = [controller.base.choice(observation) for observation in resets]
        finally:
            evaluation.close()
        if paired_starts is not None and not np.array_equal(resets, paired_starts):
            raise ValueError("the two choices must use identical independent reset observations")
        paired_starts = resets
        if ordinary_choices is None:
            ordinary_choices = choices
        changes = mean(before != after for before, after in zip(ordinary_choices, choices, strict=True))
        value = mean(trial.returned for trial in trials)
        rows.append(dict(family=family, draw=draw, arm=arm, approved=admitted, fit_interactions=spent,
                         positive_programs=len(successes), dimensions=dimensions, value=value,
                         released=value if admitted else baseline, choice_change=changes))
    return rows


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::SHARDS] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        metrics = {name: mean(row[name] for row in group) for name in
                   ("fit_interactions", "positive_programs", "dimensions", "value", "released", "choice_change")}
        summary.append(dict(family=family, arm=arm, draws=len(group),
                            identified=sum(row["dimensions"] > 0 for row in group),
                            approved=sum(row["approved"] for row in group), **metrics))
    write_csv(output / "program-directions.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
