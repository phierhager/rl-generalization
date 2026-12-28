"""Competing construction on native Jumanji multi-spanning-tree graphs."""

from collections import deque
from functools import cache
from itertools import product
from random import Random

import numpy as np

from wide_transfer.panel import FALLBACK
from wide_transfer.typed_portfolio import NumericalTokens


NODES, TEAMS, GROUP_SIZE, HORIZON = 10, 2, 3, 33
REMAP, STALL, UTILITY_LIMIT = 7, .12, 3
IDLE = NODES * TEAMS
ACTIONS = tuple(range(IDLE + 1))
EDGE_ROWS = np.triu_indices(NODES, k=1)


@cache
def simulator():
    import jax
    from jumanji.environments import MMST
    from jumanji.environments.routing.mmst.generator import SplitRandomGenerator

    generator = SplitRandomGenerator(num_nodes=NODES, num_edges=16, max_degree=4, num_agents=TEAMS,
                                     num_nodes_per_agent=GROUP_SIZE, max_step=HORIZON - 1)
    native = MMST(generator=generator, time_limit=HORIZON - 1)
    return jax.jit(native.reset), jax.jit(native.step)


def shortest_walk(graph, start, required, allowed):
    remaining = frozenset(required) - {start}
    queue = deque(((start, remaining, ()),))
    seen = {(start, remaining)}
    while queue:
        node, unfinished, path = queue.popleft()
        if not unfinished:
            return path
        for next_node in graph[node]:
            if next_node not in allowed:
                continue
            child = next_node, unfinished - {next_node}
            if child not in seen:
                seen.add(child)
                queue.append((*child, (*path, next_node)))
    return None


@cache
def disjoint_plan(graph, starts, goals, limit):
    utility = tuple(sorted(set(range(NODES)) - {node for group in goals for node in group}))
    best = None
    for owners in product(range(-1, TEAMS), repeat=len(utility)):
        if sum(owner >= 0 for owner in owners) > limit:
            continue
        paths = []
        for team, (start, required) in enumerate(zip(starts, goals, strict=True)):
            allowed = set(required) | {node for node, owner in zip(utility, owners, strict=True) if owner == team}
            path = shortest_walk(graph, start, required, allowed)
            if path is None:
                break
            paths.append(path)
        if len(paths) == TEAMS:
            proposal = sum(map(len, paths)), tuple(paths)
            if best is None or proposal < best:
                best = proposal
    return best


class GraphConstruction:
    actions = ACTIONS

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        width = len(EDGE_ROWS[0]) + NODES * (1 + TEAMS) + TEAMS
        self.encoder = NumericalTokens(np.full(width, -np.inf), np.full(width, np.inf))
        self.reset_native, self.step_native = simulator()

    def read(self, law):
        graph = np.asarray(self.state.adj_matrix)
        labels = np.array(self.state.node_types, copy=True)
        positions = np.asarray(self.state.positions)
        if law == "observation":
            visible = graph[positions].any(axis=0)
            visible[positions] = True
            labels[~visible] = -2
        claims = np.asarray(self.state.connected_nodes_index) >= 0
        return self.encoder.read(np.r_[graph[EDGE_ROWS], labels, claims.ravel(), positions], revision=law == "observation")

    def reset(self, regime, active):
        import jax

        self.state, _ = self.reset_native(jax.random.PRNGKey(self.rng.getrandbits(32)))
        self.noise = Random(self.rng.getrandbits(64))
        self.encoder.reset()
        return self.read(regime if active else "stationary")

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        index = (command + REMAP) % len(ACTIONS) if law == "actions" else command
        positions = np.array(self.state.positions, copy=True)
        if index != IDLE and (law != "dynamics" or self.noise.random() >= STALL):
            owner, node = divmod(index, NODES)
            positions[owner] = node
        self.state, outcome = self.step_native(self.state, positions)
        occupied = (np.asarray(self.state.connected_nodes_index) >= 0).any(axis=0)
        used = int(np.sum(occupied & (np.asarray(self.state.node_types) == -1)))
        won = bool(np.asarray(self.state.finished_agents).all()) and (law != "objective" or used <= UTILITY_LIMIT)
        done = bool(outcome.last())
        return self.read(law), (1. if won else self.floor) if done else 0., done

    def close(self):
        pass


class GraphWitness:
    def __init__(self, task, law):
        self.task, self.law = task, law

    def action(self):
        state, law = self.task.state, self.law
        positions = tuple(map(int, state.positions))
        if not int(state.step_count):
            neighbors = tuple(tuple(np.flatnonzero(row).tolist()) for row in np.asarray(state.adj_matrix))
            targets = tuple(tuple(sorted(map(int, component))) for component in np.asarray(state.nodes_to_connect))
            result = disjoint_plan(neighbors, positions, targets, UTILITY_LIMIT if law == "objective" else NODES)
            self.paths = [deque(path) for path in result[1]] if result is not None else None
        if self.paths is None:
            return FALLBACK
        for team, path in enumerate(self.paths):
            if path and positions[team] == path[0]:
                path.popleft()
            if path:
                index = team * NODES + path[0]
                return (index - REMAP) % len(ACTIONS) if law == "actions" else index
        return FALLBACK
