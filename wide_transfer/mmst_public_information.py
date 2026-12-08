"""Compare public graph decisions under unresolved terminal labels."""

import argparse
from functools import cache
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_switch_study import WITNESS_DRAWS
from wide_transfer.completion_portfolio_mmst import EDGE_ROWS, GROUP_SIZE, NODES, TEAMS, shortest_walk
from wide_transfer.completion_portfolio_panel import NativeEpisodes, lock
from wide_transfer.panel import FALLBACK
from wide_transfer.public_readout_development import expose_public
from wide_transfer.transport_learner import CheckedTrials


MASKED, UTILITY = -2, -1
ARMS = ("robust", "largest_feasible_set")


def unpack(observation):
    values = observation.public.astype(int)
    edges = len(EDGE_ROWS[0])
    adjacency = np.zeros((NODES, NODES), dtype=bool)
    adjacency[EDGE_ROWS] = values[:edges]
    adjacency |= adjacency.T
    graph = tuple(tuple(np.flatnonzero(row).tolist()) for row in adjacency)
    labels = tuple(values[edges:edges + NODES].tolist())
    first = edges + NODES
    claims = tuple(frozenset(np.flatnonzero(row).tolist()) for row in values[first:first + TEAMS * NODES].reshape(TEAMS, NODES))
    positions = tuple(values[first + TEAMS * NODES:first + TEAMS * NODES + TEAMS].tolist())
    return graph, labels, claims, positions


def completions(labels):
    unknown = tuple(i for i, label in enumerate(labels) if label == MASKED)
    for guess in product(range(UTILITY, TEAMS), repeat=len(unknown)):
        hypothetical = list(labels)
        for node, label in zip(unknown, guess, strict=True):
            hypothetical[node] = label
        if all(hypothetical.count(team) == GROUP_SIZE for team in range(TEAMS)):
            yield tuple(hypothetical)


@cache
def shortest_remaining(graph, labels, claims, positions):
    utilities = frozenset(node for node, label in enumerate(labels) if label == UTILITY)
    free = tuple(sorted(utilities - frozenset.union(*claims)))
    goals = tuple(frozenset(node for node, label in enumerate(labels) if label == team) for team in range(TEAMS))
    best = None
    for owners in product(range(TEAMS), repeat=len(free)):
        length = 0
        for team in range(TEAMS):
            allowed = goals[team] | (utilities & claims[team]) | {
                node for node, owner in zip(free, owners, strict=True) if owner == team
            }
            path = shortest_walk(graph, positions[team], goals[team] - claims[team], allowed)
            if path is None:
                break
            length += len(path)
        else:
            best = length if best is None else min(best, length)
    return best


class GraphBeliefWitness:
    def __init__(self, observation, arm):
        graph, labels, claims, positions = unpack(observation)
        self.arm = arm
        self.possible = tuple(hypothesis for hypothesis in completions(labels)
                              if shortest_remaining(graph, hypothesis, claims, positions) is not None)
        self.revealed = {node for node, label in enumerate(labels) if label != MASKED}
        self.fragile_choices = 0

    def action(self, observation, remaining):
        graph, labels, claims, positions = unpack(observation)
        self.revealed.update(node for node, label in enumerate(labels) if label != MASKED)
        self.possible = tuple(hypothesis for hypothesis in self.possible
                              if all(label == MASKED or label == truth for label, truth in zip(labels, hypothesis, strict=True)))
        choices = []
        for team, position in enumerate(positions):
            known_goals = {node for node, label in enumerate(labels) if label == team}
            finished = all(sum(world[node] == team for node in claims[team]) == GROUP_SIZE for world in self.possible)
            if finished:
                continue
            for node in graph[position]:
                if node in claims[1 - team] or labels[node] not in (UTILITY, team):
                    continue
                next_positions = tuple(node if i == team else previous for i, previous in enumerate(positions))
                next_claims = tuple(owned | {node} if i == team else owned for i, owned in enumerate(claims))
                after = [shortest_remaining(graph, world, next_claims, next_positions) for world in self.possible]
                feasible = [distance for distance in after if distance is not None and distance < remaining]
                if not feasible:
                    continue
                revealed = len(set(graph[node]) - self.revealed)
                command = team * NODES + node
                choices.append((len(feasible), revealed, -max(feasible), -mean(feasible), node in known_goals, command))
        if not choices:
            return FALLBACK
        best = max(choices)
        if best[0] < len(self.possible):
            if self.arm == "robust":
                return FALLBACK
            self.fragile_choices += 1
        return best[-1]


def replay(arm, draw):
    name, law = "multi_spanning_tree", "observation"
    native = expose_public(NativeEpisodes(name, law, 0, f"completion-native-witness:{name}:{draw}"))
    try:
        world = CheckedTrials(native)
        observation = world.reset()
        witness = GraphBeliefWitness(observation, arm)
        compatible = len(witness.possible)
        for remaining in range(world.interface.horizon - 1, 0, -1):
            _, outcome = world.step(witness.action(observation, remaining))
            observation = outcome.observation
            if outcome.done:
                break
        if world.spent > world.interface.horizon or not outcome.done or native.blocked:
            raise ValueError("the graph comparison left the registered interaction or action limits")
        return dict(family=name, regime=law, draw=draw, arm=arm, value=outcome.reward, spent=world.spent,
                    initial_compatible=compatible, fragile_choices=witness.fragile_choices)
    finally:
        native.close()


def study(output):
    lock()
    rows = [replay(arm, draw) for arm, draw in product(ARMS, WITNESS_DRAWS)]
    cells = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        cells.append(dict(family="multi_spanning_tree", regime="observation", arm=arm, draws=len(group),
                          success=sum(row["value"] == 1. for row in group),
                          **{name: mean(row[name] for row in group) for name in
                             ("value", "spent", "initial_compatible", "fragile_choices")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "mmst-public-information.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    study(parser.parse_args().output)
