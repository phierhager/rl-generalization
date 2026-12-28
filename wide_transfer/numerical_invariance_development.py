"""Test whether continuation distances depend on arbitrary linear algebra choices."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.continuation_development import protected_data, scales
from wide_transfer.hindsight_continuous_development import GoalAdvice, case as score
from wide_transfer.program_bank_development import WORLDS


DRAWS = (900140, 900142, 900220, 900221, 900222, 900223)
REPLAY = frozenset((900140, 900142))
TARGET_RATIO = 0.35
REGULARIZATION = 0.01
ROTATIONS = 4


def moment(samples, center):
    deviations = samples - center
    return deviations.T @ deviations / len(deviations)


def inverse_root(matrix):
    values, axes = np.linalg.eigh((matrix + matrix.T) / 2)
    return (axes / np.sqrt(values)) @ axes.T


class InvariantAdvice(GoalAdvice):
    @staticmethod
    def terminal_metric(histories, rewards, floor, scale):
        dimension = len(scale)
        identity = np.eye(dimension)
        ridge = REGULARIZATION * identity
        background, goals = ([], []), ([], [])
        for index, (trajectory, reward) in enumerate(zip(histories, rewards, strict=True)):
            public = np.asarray(trajectory) / scale
            background[index % 2].extend(public[:-1])
            if reward > floor:
                goals[index % 2].append(public[-1])
        if not all(background) or not all(goals):
            return None
        responses = []
        for observed_background, terminal in zip(background, goals, strict=True):
            center = np.asarray(terminal).mean(axis=0)
            whiten = inverse_root(moment(observed_background, center) + ridge)
            ratio = whiten @ (moment(terminal, center) + ridge) @ whiten
            values, axes = np.linalg.eigh((ratio + ratio.T) / 2)
            weights = np.maximum(0, 1 - values / TARGET_RATIO)
            effect = whiten @ ((axes * weights) @ axes.T) @ whiten
            responses.append(effect / max(1, np.trace(effect)))
        precision = sum(np.linalg.solve(response + ridge, identity) for response in responses)
        common = 2 * np.linalg.solve(precision, identity) - ridge
        strength = np.trace(common)
        if strength <= 0.05:
            return None
        return identity + dimension * (common + common.T) / (2 * strength)


STRATEGIES = {"original_projection": GoalAdvice, "shared_spectral_metric": InvariantAdvice}


def rotation_errors(family, draw):
    seed = f"hindsight-continuous:{family}:{draw}"
    world = WORLDS[family](family, f"training:{seed}", capture=True)
    try:
        floor = world.interface.fixed_retreat
        _, _, rewards, _, observed = protected_data(world, seed)
        scale = scales(observed)
        histories = tuple(np.asarray(trace) / scale for trace in world.logs.values())
    finally:
        world.close()
    identity = np.eye(len(scale))
    rng = np.random.default_rng(draw)
    bases = [np.linalg.qr(rng.standard_normal(identity.shape))[0] for _ in range(ROTATIONS)]
    errors = {}
    for name, model in STRATEGIES.items():
        original = model.terminal_metric(histories, rewards, floor, np.ones(len(scale)))
        if original is None:
            original = identity
        recovery = []
        for base in bases:
            transformed = model.terminal_metric(tuple(trace @ base for trace in histories), rewards, floor, np.ones(len(scale)))
            if transformed is None:
                transformed = identity
            recovery.append(float(np.linalg.norm(base @ transformed @ base.T - original) / np.linalg.norm(original)))
        errors[name] = max(recovery)
    return errors


def develop(family, output):
    rows = []
    for draw in DRAWS:
        errors = rotation_errors(family, draw)
        for name, model in STRATEGIES.items():
            values = list(score(family, draw, model))
            baseline = values[0]["released"]
            all_examples = values[-1]
            rows.append(dict(family=family, draw=draw, study="replay" if draw in REPLAY else "new", strategy=name,
                             relative_rotation_error=errors[name], released=all_examples["released"],
                             continuation=baseline, approved=all_examples["approved"],
                             successful_trials=all_examples["successful_trials"]))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for split in ("replay", "new"):
        for name in STRATEGIES:
            group = [row for row in rows if row["strategy"] == name and row["study"] == split]
            cells.append(dict(family=family, study=split, strategy=name, draws=len(group),
                              min_relative_rotation_error=min(row["relative_rotation_error"] for row in group),
                              max_relative_rotation_error=max(row["relative_rotation_error"] for row in group),
                              released=mean(row["released"] for row in group),
                              continuation=mean(row["continuation"] for row in group)))
    write_csv(output / "numerical-invariance.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.output)
