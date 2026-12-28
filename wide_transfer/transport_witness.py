"""Evaluate achievable fifth-panel returns with privileged simulator access."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.envelope_witness import BLOCK
from wide_transfer.transport_panel import TransportEpisodes, rainy_transitions, regimes


DRAWS = range(751000, 751032)


def taxi_value(regime):
    world = TransportEpisodes("taxi", regime, 0, "privileged-taxi")
    try:
        native = world.task.env.unwrapped
        states = len(native.initial_state_distrib)
        actions = len(world.task.actions)
        transitions = rainy_transitions() if regime == "dynamics" else native.P
        branches = max(len(column) for row in transitions.values() for column in row.values())
        probabilities = np.zeros((states, actions, branches))
        successors = np.zeros((states, actions, branches), dtype=np.int64)
        success = np.zeros((states, actions, branches), dtype=bool)
        for state, row in transitions.items():
            for action, law in row.items():
                for index, (probability, successor, reward, closed) in enumerate(law):
                    probabilities[state, action, index] = probability
                    successors[state, action, index] = successor
                    success[state, action, index] = closed and reward > 0
        if not np.allclose(probabilities.sum(axis=2), 1):
            raise ValueError("a native transition law is not normalized")
        values = np.full(states, world.baseline)
        for _ in range(world.interface.horizon - 1):
            continuing = np.where(success, 1, values[successors])
            proposal = (probabilities * continuing).sum(axis=2).max(axis=1)
            values = np.maximum(world.baseline, proposal)
        distribution = native.initial_state_distrib
        if regime == "objective":
            redirected = np.zeros_like(distribution)
            for state in np.flatnonzero(distribution):
                native.s = state
                redirected[world.task.redirect()] += distribution[state]
            distribution = redirected
        return float(distribution @ values)
    finally:
        world.close()


def finger_plan(world, regime, seed):
    task = world.task
    physics = task.env.physics
    initial = physics.get_state().copy()
    duration = round(task.env.control_timestep() / physics.timestep())
    physics.named.model.dof_damping["hinge"] = task.damping * (1.65 if regime == "dynamics" else 1.0)
    options = (0, *(action for pair in task.feedback for action in pair))
    blocks = (world.interface.horizon - 1) // BLOCK
    generator = Random(seed)
    elites = []

    def simulate(sequence):
        with physics.reset_context():
            physics.set_state(initial)
        best, length = float("inf"), 0
        for action in sequence:
            control = task.actions[action]
            if regime == "actions":
                control = control[::-1].copy()
            physics.set_control(control)
            for _ in range(BLOCK):
                physics.step(duration)
                length += 1
                best = min(best, float(physics.dist_to_target()))
                if best <= 0:
                    return best, length
        return best, length

    try:
        for _ in range(6):
            results = []
            for _ in range(32):
                if elites and generator.random() < 0.85:
                    sequence = list(generator.choice(elites)[1])
                    start = generator.randrange(blocks)
                    stop = min(blocks, start + generator.randint(1, max(2, blocks // 3)))
                    sequence[start:stop] = [generator.choice(options)] * (stop - start)
                else:
                    sequence = [generator.choice(options) for _ in range(blocks)]
                distance, length = simulate(sequence)
                if distance <= 0:
                    return [action for action in sequence for _ in range(BLOCK)][:length]
                results.append((distance, sequence))
            elites = sorted(elites + results)[:6]
    finally:
        with physics.reset_context():
            physics.set_state(initial)
    return ()


def finger_value(regime, draw):
    seed = f"transport-witness:finger:{draw}"
    world = TransportEpisodes("finger", regime, 0, seed)
    try:
        world.reset()
        for action in finger_plan(world, regime, seed):
            outcome = world.step(action)[1]
            if outcome.done:
                return outcome.reward
        return world.step(world.interface.fallback)[1].reward
    finally:
        world.close()


def develop(family, regime, output):
    output.mkdir(parents=True, exist_ok=True)
    if family == "taxi":
        row = dict(family=family, regime=regime, draws=0, success=None, value=taxi_value(regime), mode="full_state_dp")
    else:
        rows = [dict(family=family, regime=regime, draw=draw, value=finger_value(regime, draw)) for draw in DRAWS]
        write_csv(output / "draws.csv", rows)
        row = dict(family=family, regime=regime, draws=len(rows), success=sum(r["value"] == 1 for r in rows),
                   value=mean(r["value"] for r in rows), mode="validated_simulator_shooting")
    write_csv(output / "witness.csv", [row])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("finger", "taxi"), required=True)
    parser.add_argument("--regime", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.regime not in regimes(args.family):
        parser.error("regime does not belong to this family")
    develop(args.family, args.regime, args.output)
