"""Measure whether public pose history suffices for the fixed landing feedback rule."""

import argparse
from csv import DictReader
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np

from confirmatory.study import write_csv, write_json
from wide_transfer.lander_controller_witness import FAMILY, control
from wide_transfer.public_readout_development import expose_public
from wide_transfer.replanning_panel import ReplanningEpisodes, regimes
from wide_transfer.replanning_study import lock
from wide_transfer.transport_learner import CheckedTrials


FIT = Path(__file__).resolve().with_name("lander-feedback-gains.csv")
CALIBRATION_DRAWS = range(996200, 996216)
DRAWS = range(996240, 996368)
ARMS = ("native_state", "public_pose", "public_pose_history")
POSE = (0, 1, 4)
SPEED = (2, 3, 5)


def saved_gains():
    with FIT.open(newline="") as handle:
        rows = list(DictReader(handle))
    result = {row["regime"]: tuple(float(row[f"gain_{axis}"]) for axis in range(6)) for row in rows}
    if len(rows) != 3 or result.keys() != {"stationary", "dynamics", "objective"}:
        raise ValueError("missing fixed coefficients from the prior feasible landing control")
    return result


def command(readout, controls, law, gains):
    public = SimpleNamespace(task=SimpleNamespace(latest=readout, controls=controls))
    return control(public, law, gains)


def calibrate(gains):
    numerators, denominators = np.zeros(3), np.zeros(3)
    samples = 0
    for draw in CALIBRATION_DRAWS:
        environment = expose_public(ReplanningEpisodes(FAMILY, "stationary", 0, f"landing-pose-calibration:{draw}"))
        try:
            world = CheckedTrials(environment)
            token = world.reset()
            previous = token.public[:8]
            for _ in range(world.interface.horizon - 1):
                action = command(previous, environment.task.controls, "stationary", gains)
                _, outcome = world.step(action)
                current = outcome.observation.public[:8]
                if not any(current[6:]) and not any(previous[6:]):
                    delta = current[list(POSE)] - previous[list(POSE)]
                    numerators += delta * current[list(SPEED)]
                    denominators += delta * delta
                    samples += 1
                if outcome.done:
                    break
                previous = current
        finally:
            environment.close()
    if not (denominators > 0).all():
        raise ValueError("the protected calibration does not identify all pose-to-speed scales")
    return numerators / denominators, samples


def case(mode, draw, arm, gains, scales):
    source = f"landing-pose-testing:{draw}"
    environment = expose_public(ReplanningEpisodes(FAMILY, mode, 0, source))
    try:
        world = CheckedTrials(environment)
        token = world.reset()
        previous = None
        absolute_error, decisions, agreement = np.zeros(3), 0, 0
        for _ in range(world.interface.horizon - 1):
            available = token.public[:8].copy()
            actual = environment.task.latest
            if arm == "native_state":
                state = actual
            else:
                state = available
                state[list(SPEED)] = 0
                if arm == "public_pose_history" and previous is not None:
                    state[list(SPEED)] = scales * (state[list(POSE)] - previous)
            previous = state[list(POSE)].copy()
            chosen = command(state, environment.task.controls, mode, gains)
            agreement += chosen == command(actual, environment.task.controls, mode, gains)
            absolute_error += np.abs(state[list(SPEED)] - actual[list(SPEED)])
            decisions += 1
            _, outcome = world.step(chosen)
            token = outcome.observation
            if outcome.done:
                break
        else:
            _, outcome = world.step(world.interface.fallback)
        if environment.blocked or world.spent > world.interface.horizon + 1:
            raise ValueError("public and native witnesses must share the registered command and time limits")
        return dict(family=FAMILY, regime=mode, draw=draw, arm=arm, steps=world.spent, value=outcome.reward,
                    agreement=agreement / decisions, **{f"speed_error_{axis}": float(error / decisions)
                                                        for axis, error in enumerate(absolute_error)})
    finally:
        environment.close()


def study(mode, output):
    lock()
    gains = saved_gains()
    scales, samples = calibrate(gains["stationary"])
    controller = gains.get(mode, gains["stationary"])
    rows = [case(mode, draw, arm, controller, scales) for draw in DRAWS for arm in ARMS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_json(output / "public-pose-calibration.json", dict(scales=scales.tolist(), observed_pairs=samples,
                                                            calibration_draws=list(CALIBRATION_DRAWS)))
    cells = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        cells.append(dict(family=FAMILY, regime=mode, arm=arm, draws=len(group), success=sum(r["value"] == 1 for r in group),
                          **{field: mean(r[field] for r in group) for field in
                             ("steps", "value", "agreement", "speed_error_0", "speed_error_1", "speed_error_2")}))
    write_csv(output / "public-pose-witness.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=regimes(FAMILY), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.regime, args.output)
