"""Separate the value of hidden velocities from the ability to infer them."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
from scipy.optimize import root

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_switch_study import WITNESS_DRAWS
from wide_transfer.motion_portfolio_panel import NativeEpisodes, lock
from wide_transfer.motion_portfolio_rendezvous import DT, THRUST, RendezvousWitness, advance
from wide_transfer.public_readout_development import expose_public
from wide_transfer.transport_learner import CheckedTrials


MODES = {"observation": "observation", "dynamics_shadow_mask": "dynamics"}
ARMS = ("full_state", "position_only", "finite_difference", "inverted_transition")
NO_THRUST = THRUST.index((0., 0.))


def infer_velocity(previous, current, command):
    difference = (current - previous) / DT

    def residual(before):
        return np.asarray(advance((*previous, *before), THRUST[command])[:2]) - current

    solved = root(residual, difference, tol=1e-10)
    if np.linalg.norm(residual(solved.x)) > 1e-10:
        raise ValueError("the known position transition could not be inverted")
    return np.asarray(advance((*previous, *solved.x), THRUST[command])[2:])


def replay(mode, arm, draw):
    law = MODES[mode]
    source = expose_public(NativeEpisodes("orbital_rendezvous", law, 0, f"motion-native-witness:orbital_rendezvous:{draw}"))
    try:
        world = CheckedTrials(source)
        proxy = SimpleNamespace(actions=source.task.actions)
        control = RendezvousWitness(proxy, law)
        observation = world.reset()
        before, command = None, None
        errors = []
        for elapsed in range(1, world.interface.horizon):
            position = observation.public[:2]
            if before is None:
                selected = NO_THRUST
            else:
                if arm == "full_state":
                    velocity = source.task.state[2:]
                elif arm == "position_only":
                    velocity = (0., 0.)
                elif arm == "finite_difference":
                    velocity = (position - before) / DT
                else:
                    velocity = infer_velocity(before, position, command)
                proxy.state = (*position, *velocity)
                errors.append(float(np.linalg.norm(np.asarray(velocity) - source.task.state[2:])))
                selected = control.action()
            command, outcome = world.step(selected)
            before, observation = position, outcome.observation
            if outcome.done:
                break
        if not outcome.done or source.blocked:
            raise ValueError("the public comparison exceeded the registered action or horizon limits")
        return dict(regime=mode, arm=arm, draw=draw, value=outcome.reward, steps=elapsed,
                    mean_velocity_error=mean(errors), max_velocity_error=max(errors))
    finally:
        source.close()


def study(output):
    lock()
    rows = [replay(mode, arm, draw) for mode, arm, draw in product(MODES, ARMS, WITNESS_DRAWS)]
    cells = []
    for mode, arm in product(MODES, ARMS):
        group = [row for row in rows if row["regime"] == mode and row["arm"] == arm]
        cells.append(dict(regime=mode, arm=arm, draws=len(group), success=sum(row["value"] == 1. for row in group),
                          value=mean(row["value"] for row in group), steps=mean(row["steps"] for row in group),
                          mean_velocity_error=mean(row["mean_velocity_error"] for row in group),
                          max_velocity_error=max(row["max_velocity_error"] for row in group)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "rendezvous-public-information.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    study(parser.parse_args().output)
