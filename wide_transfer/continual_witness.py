"""Measure attainable sixth-panel return using privileged native-state controls."""

import argparse
from collections import deque
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.continual_panel import ContinualEpisodes, regimes
from wide_transfer.envelope_witness import DIRECTIONS


FAMILIES = ("point_mass", "babyai")
DRAWS = range(871000, 871032)


def navigation_action(start, open_cells, targets):
    queue, visited = deque([(start, None)]), {start}
    while queue:
        (x, y, direction), first = queue.popleft()
        dx, dy = DIRECTIONS[direction]
        forward = x + dx, y + dy
        if forward in targets:
            return 2 if first is None else first
        choices = [(0, (x, y, (direction - 1) % 4)), (1, (x, y, (direction + 1) % 4))]
        if forward in open_cells:
            choices.append((2, (*forward, direction)))
        for action, successor in choices:
            if successor not in visited:
                visited.add(successor)
                queue.append((successor, action if first is None else first))
    return None


def babyai(world, regime):
    native = world.task.env.unwrapped
    description = native.instrs.desc
    cells = {(x, y): native.grid.get(x, y) for x in range(native.width) for y in range(native.height)}
    targets = {pos for pos, item in cells.items() if item is not None and item.type == description.type
               and (description.color is None or item.color == description.color)}
    open_cells = {pos for pos, item in cells.items() if item is None or item.can_overlap()}
    for _ in range(world.interface.horizon - 1):
        state = (*map(int, native.agent_pos), native.agent_dir)
        action = navigation_action(state, open_cells, targets)
        if action is None:
            break
        if regime == "actions":
            action = (1, 0, 2)[action]
        result = world.step(action)[1]
        if result.done:
            return result.reward
    return world.step(world.interface.fallback)[1].reward


def point_mass(world, regime):
    task = world.task
    physics = task.env.physics
    physics.model.dof_damping[:] = task.damping * (1.75 if regime == "dynamics" else 1.0)
    target_shift = np.array((0.16, -0.11, 0.0)) if regime == "objective" else 0.0
    physics.named.model.geom_pos["target"] = task.target + target_shift
    simulator = physics.copy(share_model=True)
    radius = physics.named.model.geom_size["target", 0]
    steps = round(task.env.control_timestep() / physics.timestep())
    controls = tuple(-control if regime == "actions" else control for control in task.actions)

    def score(control, state, lookahead):
        with simulator.reset_context():
            simulator.set_state(state)
            simulator.set_control(control)
        for depth in range(lookahead):
            simulator.step(steps)
            distance = simulator.mass_to_target_dist()
            if distance <= radius:
                return 0, depth, distance
        return 1, 0, distance

    remaining = world.interface.horizon - 1
    while remaining:
        initial = physics.get_state()
        lookahead = min(remaining, 6)
        scores = [score(control, initial, lookahead) for control in controls]
        action = min(range(len(controls)), key=scores.__getitem__)
        for _ in range(min(remaining, 3)):
            result = world.step(action)[1]
            remaining -= 1
            if result.done:
                return result.reward
    return world.step(world.interface.fallback)[1].reward


def value(family, regime, draw):
    world = ContinualEpisodes(family, regime, 0, f"continual-witness:{family}:{draw}")
    try:
        world.reset()
        policy = point_mass if family == "point_mass" else babyai
        return policy(world, regime)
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
