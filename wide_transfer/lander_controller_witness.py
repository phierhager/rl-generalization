"""Fit independent native feedback witnesses for the registered landing task."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import beta, qmc

from confirmatory.study import write_csv
from wide_transfer.replanning_panel import ReplanningEpisodes, regimes
from wide_transfer.replanning_study import lock
from wide_transfer.replanning_witness import lander_action


FAMILY = "continuous_lander"
FIT_MODES = ("stationary", "dynamics", "objective")
FIT_DRAWS = range(996000, 996008)
SCORE_DRAWS = range(996100, 996164)
DEFAULT = np.asarray((0.5, 1.0, 0.5, 1.0, 0.5, 0.5))


def control(world, regime, gains):
    state = world.task.latest
    target = 0.075 if regime == "objective" else 0.0
    x = state[0] - target
    position, speed, angle, angular_speed, height, descent = gains
    target_angle = np.clip(position * x + speed * state[2], -0.4, 0.4)
    rotation = angle * (target_angle - state[4]) - angular_speed * state[5]
    thrust = height * (0.55 * abs(x) - state[1]) - descent * state[3]
    if state[6] or state[7]:
        rotation = 0.0
        thrust = -descent * state[3]
    command = np.clip((20 * thrust - 1, -20 * rotation), -1, 1)
    if regime == "actions":
        command[1] *= -1
    return int(np.square(world.task.controls - command).sum(axis=1).argmin())


def feasible(regime, draw, gains):
    world = ReplanningEpisodes(FAMILY, regime, 0, f"lander-feedback-witness:{draw}")
    try:
        world.reset()
        for _ in range(world.interface.horizon - 1):
            command = lander_action(world, regime) if gains is None else control(world, regime, gains)
            _, outcome = world.step(command)
            if outcome.done:
                return outcome.reward, world.spent
        return world.step(world.interface.fallback)[1].reward, world.spent
    finally:
        world.close()


def fit():
    scales = qmc.Sobol(d=len(DEFAULT), scramble=True, seed=617).random_base2(m=6)
    candidates = np.vstack((DEFAULT, DEFAULT * np.exp2(2 * scales - 1)))
    selected, rows = {}, []
    for mode in FIT_MODES:
        counts = [sum(feasible(mode, draw, gains)[0] == 1 for draw in FIT_DRAWS) for gains in candidates]
        choice = int(np.argmax(counts))
        selected[mode] = candidates[choice]
        for index, (success, gains) in enumerate(zip(counts, candidates, strict=True)):
            rows.append(dict(regime=mode, candidate=index, fitted=index == choice, success=success,
                             **{f"gain_{axis}": value for axis, value in enumerate(gains)}))
    return selected, rows


def study(output):
    lock()
    output.mkdir(parents=True, exist_ok=True)
    selected, fit_rows = fit()
    rows, summary = [], []
    modes = regimes(FAMILY)
    for mode in modes:
        gains = selected[mode if mode in selected else "stationary"]
        for arm, model in (("native_heuristic", None), ("checked_feedback", gains)):
            group = [dict(family=FAMILY, regime=mode, arm=arm, draw=draw, value=value, steps=spent)
                     for draw in SCORE_DRAWS for value, spent in (feasible(mode, draw, model),)]
            rows.extend(group)
            success = sum(row["value"] == 1 for row in group)
            tail = 0.025 / (2 * len(modes))
            lower = float(beta.ppf(tail, success, len(group) - success + 1)) if success else 0.0
            summary.append(dict(family=FAMILY, regime=mode, arm=arm, draws=len(group), success=success,
                                value=mean(row["value"] for row in group), normalized_gain_lower=lower,
                                steps=mean(row["steps"] for row in group)))
    write_csv(output / "fit.csv", fit_rows)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "lander-feedback-witness.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.output)
