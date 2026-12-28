"""Isolate whether observed terminal poses help protected reward discovery."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.goal_free_exploration_development import REGIMES, SHARDS, WORLDS, compare
from wide_transfer.verify_replanning import verify_replanning


ARMS = ("pulse_endpoints", "terminal_endpoints", "steady_terminal")
DRAWS = range(900680, 900686)
MIN_TERMINALS = 3
MIN_CORRELATION = .90


def quiet_readout(trials, actions):
    folds = [[], []]
    for index, trial in enumerate(trials):
        folds[index % 2].extend(outcome.observation.public for _, action, outcome in trial.trace if action in actions)
    if min(map(len, folds)) < 32:
        return {}
    current, difference, correlations = [], [], []
    for fold in folds:
        pose, change = np.hsplit(np.asarray(fold), 2)
        current.append(pose)
        difference.append(change)
        pose, change = pose - pose.mean(axis=0), change - change.mean(axis=0)
        norm = np.linalg.norm(pose, axis=0)[:, None] * np.linalg.norm(change, axis=0)
        agreement = pose.T @ change / np.maximum(norm, 1e-12)
        np.fill_diagonal(agreement, 0)
        correlations.append(agreement)

    shared = np.where(correlations[0] * correlations[1] > 0,
                      np.minimum(np.abs(correlations[0]), np.abs(correlations[1])), 0)
    earliest, changes = np.vstack(current), np.vstack(difference)
    recovery = {}
    for readout in range(len(shared)):
        source = int(shared[readout].argmax())
        if shared[readout, source] < MIN_CORRELATION:
            continue
        feature, derivative = earliest[:, readout], changes[:, source]
        centered = derivative - derivative.mean()
        scale = np.dot(centered, feature - feature.mean()) / np.dot(centered, centered)
        recovery[readout] = feature.mean() - scale * derivative.mean()
    return recovery


def terminal_targets(arm, dynamics, trials, actions):
    ends = [trial.trace[-1][2].observation.public for trial in trials if trial.trace
            and trial.trace[-1][1] in actions and trial.trace[-1][2].done]
    options = dynamics.targets if dynamics.dimensions else None
    steady = quiet_readout(trials, actions) if len(ends) >= MIN_TERMINALS else {}
    if options is not None and len(ends) >= MIN_TERMINALS and arm != "pulse_endpoints":
        raw = np.asarray(ends).copy()
        if arm == "steady_terminal":
            raw[:, raw.shape[1] // 2:] = 0
            for field, value in steady.items():
                raw[:, field] = value
        options = dynamics.encode(raw)
    return options, False, dict(terminal_examples=len(ends), neutralized_fields=len(steady))


def study(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES
            for row in compare(family, mode, draw, ARMS, "terminal-public-targets", terminal_targets)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
            progress = [row["progress"] for row in group if row["progress"] is not None]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                              approved=sum(row["approved"] for row in group), progress=mean(progress) if progress else None,
                              **{field: mean(row[field] for row in group) for field in
                                 ("terminal_examples", "neutralized_fields", "goal_trials", "goal_rewards",
                                  "initial_rewards", "later_rewards", "value", "released")}))
    write_csv(output / "terminal-targets.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
