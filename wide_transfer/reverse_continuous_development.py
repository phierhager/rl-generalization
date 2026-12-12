"""Compose witnessed numerical transitions backwards from reward-positive outcomes."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from confirmatory.study import write_csv
from online_study.learning import Representation
from wide_transfer.continuation_development import CheckedContinuation, ContinuationBank, protected_data, scales
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.program_bank_development import ResetChoice, WORLDS, checked


ARMS = ("reset_program", "checked_continuation", "reverse_graph")
DRAWS = range(900120, 900128)
SHARDS = 2
NEIGHBORS = 12
SCORE_RESETS = 32


class TransitionGraph:
    def __init__(self, paths, histories, rewards, floor, scale):
        before, after, moves, folds, rewarded = [], [], [], [], []
        for index, (commands, observations, reward) in enumerate(zip(paths, histories, rewards, strict=True)):
            states = np.asarray(observations) / scale
            transitions = len(states) - 1
            if transitions == 0:
                continue
            if transitions > len(commands):
                raise ValueError("protected move histories and numerical observations are misaligned")
            before.extend(states[:-1])
            after.extend(states[1:])
            moves.extend(commands[:transitions])
            folds.extend([index % 2] * transitions)
            rewarded.extend([False] * (transitions - 1) + [reward > floor])
        self.valid = False
        self.reachable = 0
        if not any(rewarded) or len(set(folds)) < 2:
            return

        self.scale = scale
        self.before, self.after, self.moves = map(np.asarray, (before, after, moves))
        groups = np.asarray(folds)
        held_out = [cKDTree(self.before[groups != i]).query(self.before[groups == i])[0] for i in (0, 1)]
        self.radius = max(0.05, float(np.quantile(np.concatenate(held_out), 0.85)))
        self.delta = self.after - self.before
        self.errors = self.checked_errors(groups)
        self.tree = cKDTree(self.before)
        self.cost = self.distance_to_reward(np.asarray(rewarded))
        self.reachable = int(np.isfinite(self.cost).sum())
        self.valid = self.reachable > 0

    def checked_errors(self, groups):
        errors = {}
        for action in np.unique(self.moves):
            selected = self.moves == action
            residuals = []
            for fold in (0, 1):
                identified = np.flatnonzero(selected & (groups != fold))
                checked = np.flatnonzero(selected & (groups == fold))
                if len(identified) < 8 or len(checked) < 8:
                    continue
                distances, nearest = cKDTree(self.before[identified]).query(self.before[checked])
                differences = self.delta[checked] - self.delta[identified[nearest]]
                residuals.extend(np.linalg.norm(differences[distances <= self.radius], axis=1))
            if len(residuals) >= 16:
                errors[int(action)] = max(0.05, float(np.quantile(residuals, 0.9)))
        return errors

    def distance_to_reward(self, rewarded):
        n = len(self.moves)
        successors, predecessors, costs = [], [], []
        gaps, adjacent = self.tree.query(self.after, k=min(NEIGHBORS, n))
        for i, (distances, neighbors) in enumerate(zip(gaps, adjacent, strict=True)):
            if self.moves[i] not in self.errors:
                continue
            if rewarded[i]:
                successors.append(n)
                predecessors.append(i)
                costs.append(1.0)
                continue
            for gap, j in zip(distances, neighbors, strict=True):
                if gap <= self.radius and j != i:
                    successors.append(j)
                    predecessors.append(i)
                    costs.append(1.0 + 2.0 * gap / self.radius)
        graph = csr_matrix((costs, (successors, predecessors)), shape=(n + 1, n + 1))
        return dijkstra(graph, indices=n, directed=True)[:-1]

    def choose(self, state, remaining):
        distances, indices = self.tree.query(state, k=min(NEIGHBORS, len(self.moves)))
        scores = self.cost[indices] + distances / self.radius
        scores[distances > self.radius] = np.inf
        choice = scores.argmin()
        return int(indices[choice]) if scores[choice] < remaining else None


class GraphControl:
    representation = Representation()

    def __init__(self, world, graph):
        self.world, self.graph = world, graph
        self.horizon = world.interface.horizon
        self.fallback = world.interface.fallback
        self.guards, self.table = {}, {}

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1:
            return self.fallback
        if remaining == self.horizon:
            self.expected, self.stops = None, 0
        seen = self.world.current / self.graph.scale
        if self.expected is not None and np.linalg.norm(seen - self.expected) > self.tolerance:
            self.stops += 1
            return self.fallback
        choice = self.graph.choose(seen, remaining)
        if choice is None:
            return self.fallback
        action = int(self.graph.moves[choice])
        self.expected = seen + self.graph.delta[choice]
        self.tolerance = self.graph.errors[action]
        return action


def case(family, draw):
    make = WORLDS[family]
    seed = f"reverse-continuous:{family}:{draw}"
    training = make(family, f"training:{seed}", capture=True)
    try:
        floor = training.interface.fixed_retreat
        paths, starts, rewards, traces, visited = protected_data(training, seed)
        reset_scale, motion_scale = scales(starts), scales(visited)
        examples = ContinuationBank(traces, motion_scale)
        graph = TransitionGraph(paths, training.logs.values(), rewards, floor, motion_scale)
        fit_steps = training.spent
    finally:
        training.close()
    positive = np.flatnonzero(rewards > floor)

    def candidate(world, arm):
        if arm == "reverse_graph" and graph.valid:
            return DeadlineController(GraphControl(world, graph))
        if arm == "checked_continuation" and examples.radius is not None:
            return DeadlineController(CheckedContinuation(world, examples))
        return DeadlineController(ResetChoice(world, paths, starts, positive, reset_scale))

    for arm in ARMS:
        audit = make(family, f"checking:{seed}")
        try:
            approved = checked(audit, candidate(audit, arm))
        finally:
            audit.close()
        world = make(family, f"evaluation:{seed}")
        try:
            policy = candidate(world, arm)
            cap = world.interface.horizon + 1
            values, stops = [], []
            for _ in range(SCORE_RESETS):
                values.append(episode(world, world.spent + cap, policy).returned)
                stops.append(getattr(policy.base, "stops", 0))
        finally:
            world.close()
        value = mean(values)
        yield dict(family=family, draw=draw, arm=arm, fit_steps=fit_steps, reward_programs=len(positive),
                   eligible=graph.valid, reachable_states=graph.reachable, approved=approved, value=value,
                   released=value if approved else floor, forecast_stops=mean(stops))


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::SHARDS] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for arm in ARMS:
        subset = [row for row in rows if row["arm"] == arm]
        cells.append(dict(family=family, arm=arm, draws=len(subset), released_draws=sum(row["approved"] for row in subset),
                          eligible=sum(row["eligible"] for row in subset), **{name: mean(row[name] for row in subset) for name in
                          ("reward_programs", "reachable_states", "value", "released", "forecast_stops")}))
    write_csv(output / "reverse-continuous.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
