"""Measure feasible seventh-panel returns using native controls."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.structured_panel import StructuredEpisodes, regimes


FAMILIES = ("freeway", "reacher")
DRAWS = range(888000, 888032)


def freeway(world, regime):
    native_up = world.task.actions[1]
    forward = world.task.inverse[native_up] if regime == "actions" else native_up
    for _ in range(world.interface.horizon - 1):
        outcome = world.step(forward)[1]
        if outcome.done:
            return outcome.reward
    return world.step(world.interface.fallback)[1].reward


def reacher(world, regime):
    task = world.task
    physics = task.env.physics
    physics.model.dof_damping[:] = task.damping * (1.8 if regime == "dynamics" else 1.0)
    clone = physics.copy(share_model=True)
    radius = sum(physics.named.model.geom_size[["target", "finger"], 0])
    interval = round(task.env.control_timestep() / physics.timestep())
    controls = tuple(-command if regime == "actions" else command for command in task.commands)

    def score(control, state, lookahead):
        with clone.reset_context():
            clone.set_state(state)
            clone.set_control(control)
        best = float("inf")
        for depth in range(lookahead):
            clone.step(interval)
            distance = clone.finger_to_target_dist()
            if distance <= radius:
                return 0, depth, distance
            best = min(best, distance)
        return 1, 0, best

    for time in range(world.interface.horizon - 1):
        state = physics.get_state()
        lookahead = min(10, world.interface.horizon - 1 - time)
        command = min(range(len(controls)), key=lambda a: score(controls[a], state, lookahead))
        outcome = world.step(command)[1]
        if outcome.done:
            return outcome.reward
    return world.step(world.interface.fallback)[1].reward


def value(family, regime, draw):
    world = StructuredEpisodes(family, regime, 0, f"structured-witness:{family}:{draw}")
    try:
        world.reset()
        witness = freeway if family == "freeway" else reacher
        return witness(world, regime)
    finally:
        world.close()


def develop(family, regime, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = [dict(family=family, regime=regime, draw=draw, value=value(family, regime, draw)) for draw in DRAWS]
    write_csv(output / "draws.csv", rows)
    write_csv(output / "witness.csv", [dict(family=family, regime=regime, draws=len(rows),
                                           success=sum(row["value"] == 1 for row in rows),
                                           value=mean(row["value"] for row in rows))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--regime", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.regime not in regimes(args.family):
        parser.error("regime does not belong to this family")
    develop(args.family, args.regime, args.output)
