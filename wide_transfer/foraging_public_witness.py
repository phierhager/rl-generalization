"""Check how much native foraging gain is feasible from the public views."""

import argparse
from collections import Counter, deque
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.available_feedback_panel import AvailableEpisodes, FORAGE_VIEW, ForageTask
from wide_transfer.available_feedback_witness import FORAGE_MOVES, ForageWitness, command_index, near, offset
from wide_transfer.panel import REGIMES
from wide_transfer.public_readout_development import expose_public
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_available_feedback import verify_available_feedback


FAMILY = "level_foraging"
ARMS = ("random_public", "geometry_public", "native_state")
DRAWS = range(1057000, 1057064)
SHARDS = 8
SMOKE = 1057080


def geometry(views):
    own = views[:, 2, :2]
    if views[0, 3, 2] > 0:
        relative = views[0, 3, :2] - own[0]
    elif views[1, 3, 2] > 0:
        relative = own[1] - views[1, 3, :2]
    else:
        return None, frozenset()
    positions = (0, 0), tuple(map(int, relative))
    meals = set()
    for view, origin, anchor in zip(views, own, positions, strict=True):
        for row, col, level in view[:2]:
            if level > 0:
                meals.add((anchor[0] + int(row - origin[0]), anchor[1] + int(col - origin[1])))
    return positions, frozenset(meals)


def continuation(positions, meals, allowed):
    points = np.asarray([*positions, *meals])
    lower, upper = points.min(axis=0) - 1, points.max(axis=0) + 1
    rectangle = set(product(range(lower[0], upper[0] + 1), range(lower[1], upper[1] + 1)))
    open_nodes = deque([(positions, None)])
    seen = {positions}
    while open_nodes:
        current, first = open_nodes.popleft()
        if any(all(near(player, meal) for player in current) for meal in meals):
            if first is not None or allowed[:, 5].all():
                return (5, 5) if first is None else first
        for player, position in enumerate(current):
            other = current[1 - player]
            for command, delta in enumerate(FORAGE_MOVES[1:], 1):
                if first is None and not allowed[player, command]:
                    continue
                moved = offset(position, delta)
                if moved in meals or moved == other or moved not in rectangle:
                    continue
                following = (moved, other) if player == 0 else (other, moved)
                if following not in seen:
                    immediate = (command, 0) if player == 0 else (0, command)
                    open_nodes.append((following, first if first is not None else immediate))
                    seen.add(following)
    return None


class PublicForage:
    def __init__(self, mode, seed, use_geometry):
        self.mode = mode
        self.rng = Random(seed)
        self.use_geometry = use_geometry
        self.visits = Counter()
        self.partner_seen = self.food_seen = self.planned = 0

    def action(self, observation):
        raw = observation.public[:36]
        views = raw[:24].reshape(2, 4, 3)
        available = raw[24:].reshape(2, 6).astype(bool)
        allowed = [pair for pair in ForageTask.actions if available[0, pair[0]] and available[1, pair[1]]]
        positions, meals = geometry(views)
        self.partner_seen += positions is not None
        self.food_seen += (views[:, :2, 2] > 0).any()
        plan = continuation(positions, meals, available) if self.use_geometry and meals else None
        if plan is not None:
            self.planned += 1
            command = plan
        elif not self.use_geometry:
            command = self.rng.choice(allowed)
        else:
            moves = [pair for pair in allowed if 5 not in pair and pair != (0, 0)] or allowed
            observed = tuple(map(int, raw))
            if positions is None and self.rng.random() < .8:
                command = max(moves, key=lambda pair: (sum(a in (1, 3) for a in pair), self.rng.random()))
            elif positions is not None:
                def priority(pair):
                    ends = [offset(position, FORAGE_MOVES[move]) for position, move in zip(positions, pair, strict=True)]
                    distance = sum(abs(a - b) for a, b in zip(*ends, strict=True))
                    return self.visits[observed, pair] + 2 * max(0, distance - FORAGE_VIEW), self.rng.random()

                command = min(moves, key=priority)
            else:
                command = min(moves, key=lambda pair: (self.visits[observed, pair], self.rng.random()))
            self.visits[observed, command] += 1
        actual = ForageTask.remap(command) if self.mode == "actions" else command
        return ForageTask.actions.index(actual)


def assess(mode, draw, arm):
    seed = f"foraging-public-witness:{draw}"
    environment = expose_public(AvailableEpisodes(FAMILY, mode, 0, seed))
    try:
        world = CheckedTrials(environment)
        horizon = world.interface.horizon
        observation = world.reset()
        public = PublicForage(mode, f"public-actions:{seed}", arm == "geometry_public")
        controller = ForageWitness(environment.task, mode, horizon) if arm == "native_state" else public
        floor = world.interface.fixed_retreat
        for remaining in range(horizon, 0, -1):
            if remaining <= 1:
                command = world.interface.fallback
            else:
                command = controller.action() if arm == "native_state" else controller.action(observation)
            _, outcome = world.step(command)
            if outcome.done:
                break
            observation = outcome.observation
        if not outcome.done or environment.blocked or outcome.reward < floor:
            raise ValueError("an independently assessed policy left the protected native interface")
        return dict(family=FAMILY, regime=mode, draw=draw, arm=arm, value=outcome.reward,
                    gain=outcome.reward > floor, interactions=world.spent, planned=public.planned,
                    partner_seen=public.partner_seen, food_seen=int(public.food_seen))
    finally:
        environment.close()


def study(shard, output, smoke):
    verify_available_feedback()
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [assess(mode, draw, arm) for draw, mode, arm in product(draws, REGIMES, ARMS)]
    cells = []
    for mode, arm in product(REGIMES, ARMS):
        group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        cells.append(dict(family=FAMILY, regime=mode, arm=arm, draws=len(group), gains=sum(r["gain"] for r in group),
                          **{f: mean(r[f] for r in group) for f in ("value", "interactions", "planned", "partner_seen", "food_seen")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "foraging-public-witness.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
