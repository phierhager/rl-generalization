"""Measure attainable return with evaluator access to the fourth panel's native state."""

import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.envelope_panel import EnvelopeEpisodes, regimes


FAMILIES = ("doorkey", "ball_in_cup")
DRAWS = range(691000, 691032)
DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))
SWAP = (1, 0, 2, 5, 4, 3, 6)
BLOCK = 4


@dataclass(frozen=True)
class Layout:
    open_cells: frozenset
    key: tuple
    door: tuple
    goal: tuple


def key_route(layout, initial):
    """Find the first action of a shortest plan in the visible native layout."""
    queue = deque([(initial, None)])
    visited = {initial}
    while queue:
        state, first = queue.popleft()
        x, y, direction, holding, unlocked = state
        if (x, y) == layout.goal:
            return first
        dx, dy = DIRECTIONS[direction]
        target = (x + dx, y + dy)
        choices = [(0, (x, y, (direction - 1) % 4, holding, unlocked)),
                   (1, (x, y, (direction + 1) % 4, holding, unlocked))]
        if target in layout.open_cells and (target != layout.key or holding) and (target != layout.door or unlocked):
            choices.append((2, (*target, direction, holding, unlocked)))
        if target == layout.key and not holding:
            choices.append((3, (x, y, direction, True, unlocked)))
        if target == layout.door and holding and not unlocked:
            choices.append((5, (x, y, direction, holding, True)))
        for action, successor in choices:
            if successor not in visited:
                visited.add(successor)
                queue.append((successor, action if first is None else first))
    return None


def doorkey(world, regime):
    native = world.task.env.unwrapped
    cells = {(x, y): native.grid.get(x, y) for x in range(native.width) for y in range(native.height)}
    key, door, goal = (next(position for position, item in cells.items() if item is not None and item.type == kind)
                       for kind in ("key", "door", "goal"))
    opened = frozenset(position for position, obj in cells.items() if obj is None or obj.type in ("door", "key", "goal"))
    layout = Layout(opened, key, door, goal)
    for remaining in range(world.interface.horizon, 0, -1):
        state = (*map(int, native.agent_pos), native.agent_dir, native.carrying is not None, cells[door].is_open)
        next_action = key_route(layout, state) if remaining > 1 else None
        if next_action is None:
            return world.step(world.interface.fallback)[1].reward
        action = SWAP[next_action] if regime == "actions" else next_action
        outcome = world.step(action)[1]
        if outcome.done:
            return outcome.reward
    raise AssertionError("the witness must terminate")


def cup_plan(world, regime, seed):
    """Shoot action sequences in the native simulator, then replay any solution."""
    task = world.task
    physics = task.env.physics
    initial = physics.get_state().copy()
    duration = round(task.env.control_timestep() / physics.timestep())
    physics.model.actuator_gear[:] = (0.75 if regime == "dynamics" else 1.0) * task.gear
    orientation = -1 if regime == "actions" else 1
    clearance = physics.named.model.site_size["target", [0, 2]] - physics.named.model.geom_size["ball", 0]
    if regime == "objective":
        clearance *= 0.75
    actions = (0, *(a for pair in task.feedback for a in pair))
    blocks = (world.interface.horizon - 1) // BLOCK
    generator = Random(seed)
    elites = []

    def simulate(sequence):
        with physics.reset_context():
            physics.set_state(initial)
        best, length = float("inf"), 0
        for action in sequence:
            physics.set_control(orientation * task.actions[action])
            for _ in range(BLOCK):
                physics.step(duration)
                length += 1
                best = min(best, float(np.max(np.abs(physics.ball_to_target()) / clearance)))
                if best < 1:
                    return best, length
        return best, length

    try:
        for _ in range(6):
            population = []
            for _ in range(32):
                if elites and generator.random() < 0.85:
                    sequence = list(generator.choice(elites)[1])
                    start = generator.randrange(blocks)
                    length = generator.randint(1, max(2, blocks // 3))
                    sequence[start:start + length] = [generator.choice(actions)] * len(sequence[start:start + length])
                else:
                    sequence = [generator.choice(actions) for _ in range(blocks)]
                distance, length = simulate(sequence)
                if distance < 1:
                    return [action for action in sequence for _ in range(BLOCK)][:length]
                population.append((distance, sequence))
            elites = sorted(elites + population)[:6]
    finally:
        with physics.reset_context():
            physics.set_state(initial)
    return ()


def run_case(family, regime, draw):
    seed = f"envelope-witness:{family}:{draw}"
    world = EnvelopeEpisodes(family, regime, 0, seed)
    try:
        world.reset()
        if family == "doorkey":
            return doorkey(world, regime)
        for action in cup_plan(world, regime, seed):
            outcome = world.step(action)[1]
            if outcome.done:
                return outcome.reward
        return world.step(world.interface.fallback)[1].reward
    finally:
        world.close()


def study(family, regime, output):
    rows = [dict(family=family, regime=regime, draw=draw, value=run_case(family, regime, draw)) for draw in DRAWS]
    output.mkdir(parents=True, exist_ok=True)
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
    study(args.family, args.regime, args.output)
