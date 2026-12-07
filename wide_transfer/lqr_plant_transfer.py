"""Measure how much native plant re-sampling costs a known-model controller."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer.checked_command_native_lqr import LqrWitness
from wide_transfer.checked_command_panel import NativeEpisodes
from wide_transfer.transport_learner import CheckedTrials


REGIMES = ("stationary", "dynamics")
DRAWS = range(1055900, 1055964)
FLOOR = .25


def plant(mode, seed):
    return NativeEpisodes("procedural_lqr", mode, 0, seed)


def payout(mode, plant_seed, reset_seed, gains=None):
    environment = plant(mode, plant_seed)
    try:
        task = environment.task
        task.rng.seed(reset_seed)
        checked = CheckedTrials(environment)
        checked.reset()
        controller = LqrWitness(task, mode)
        if gains is not None:
            controller.gains = gains
        for _ in range(checked.interface.horizon - 1):
            _, outcome = checked.step(controller.action())
            if outcome.done:
                break
        if not outcome.done or environment.blocked:
            raise ValueError("a known-model control left the registered task interface")
        return outcome.reward, task.initial.copy(), task.a.copy(), task.b.copy()
    finally:
        environment.close()


def case(mode, draw):
    source = f"lqr-plant-source:{draw}"
    target = f"lqr-plant-target:{draw}"
    reset = f"lqr-plant-reset:{draw}"
    fitting = plant(mode, source)
    try:
        gains = LqrWitness(fitting.task, mode).gains
        source_a, source_b = fitting.task.a.copy(), fitting.task.b.copy()
    finally:
        fitting.close()

    retained, start_same, a_same, b_same = payout(mode, source, reset, gains)
    transfer, start_new, a_new, b_new = payout(mode, target, reset, gains)
    matched, start_matched, a_matched, b_matched = payout(mode, target, reset)
    if (not np.array_equal(a_same, source_a) or not np.array_equal(b_same, source_b)
            or not np.array_equal(start_same, start_new) or not np.array_equal(start_new, start_matched)
            or not np.array_equal(a_new, a_matched) or not np.array_equal(b_new, b_matched)):
        raise ValueError("the LQR comparison changed its matched reset state or a shared plant")
    return dict(draw=draw, regime=mode, retained_plant=retained, transferred_plant=transfer, matched_plant=matched,
                transition_difference=float(np.linalg.norm(a_new - source_a)),
                actuation_difference=float(np.linalg.norm(b_new - source_b)))


def study(mode, output):
    rows = [case(mode, draw) for draw in DRAWS]
    width = 1 - FLOOR
    differences = [row["transferred_plant"] - row["matched_plant"] for row in rows]
    scaled = [(d + width) / (2 * width) for d in differences]
    tail = .05 / (2 * len(REGIMES))
    cell = dict(regime=mode, draws=len(rows),
                **{field: mean(r[field] for r in rows) for field in
                   ("retained_plant", "transferred_plant", "matched_plant", "transition_difference", "actuation_difference")},
                transfer_difference=mean(differences),
                difference_lower=2 * width * lower_mean(scaled, tail) - width,
                difference_upper=width - 2 * width * lower_mean([1 - x for x in scaled], tail))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "plant-transfer.csv", [cell])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", dest="mode", choices=REGIMES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))
