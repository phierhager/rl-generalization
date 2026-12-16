"""Compute exact full-information value under the registered color substitutions."""

import argparse
from functools import cache
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer.partial_repair_panel import COLOR_SLIP, FAMILIES, PartialRepairEpisodes, minimum_coloring
from wide_transfer.partial_repair_study import lock
from wide_transfer.partial_repair_witness import ColoringWitness
from wide_transfer.transport_learner import CheckedTrials


FAMILY = "graph_coloring"
REGIMES = ("stationary", "dynamics")
ARMS = ("registered_witness", "optimal")
DRAWS = range(1053500, 1053564)
SHARDS = 4


class Oracle:
    def __init__(self, graph, slip):
        self.size = len(graph)
        self.neighbors = tuple(tuple(np.flatnonzero(row[:node])) for node, row in enumerate(graph))
        self.original_optimum = len(np.unique(minimum_coloring(graph)))
        self.slip = slip
        self.solve = cache(self.solve)

    def solve(self, prefix):
        used = max(prefix, default=-1) + 1
        if len(prefix) == self.size:
            return (self.size + 1 - used) / (self.size + 1 - self.original_optimum), None
        illegal = {prefix[i] for i in self.neighbors[len(prefix)]}
        values = [0.0 if color in illegal else self.solve((*prefix, color))[0] for color in range(used + 1)]
        if self.size == 1:
            return values[0], 0
        total = sum(values[:-1]) + (self.size - used) * values[-1]
        expected = [(1 - self.slip) * value + self.slip * (total - value) / (self.size - 1) for value in values]
        command = max(range(len(values)), key=expected.__getitem__)
        return expected[command], command

    def action(self, assigned):
        labels = list(dict.fromkeys(map(int, assigned)))
        canonical = tuple(labels.index(int(color)) for color in assigned)
        _, command = self.solve(canonical)
        return labels[command] if command < len(labels) else next(i for i in range(self.size) if i not in labels)


def trial(draw, mode):
    prior = None
    for arm in ARMS:
        environment = PartialRepairEpisodes(FAMILY, mode, 0, f"coloring-stochastic-oracle:{draw}")
        try:
            world = CheckedTrials(environment)
            world.reset()
            task = environment.task
            graph = np.asarray(task.state.adj_matrix)
            if prior is not None and not np.array_equal(graph, prior):
                raise ValueError("matched oracle controllers started from different random graphs")
            prior = graph.copy()
            oracle = Oracle(graph, COLOR_SLIP if mode == "dynamics" else 0.0)
            expected = task.floor + (1 - task.floor) * oracle.solve(())[0]
            witness = ColoringWitness(task, mode, draw)
            for step in range(oracle.size):
                current = int(task.state.current_node_index)
                assigned = np.asarray(task.state.colors)
                if current != step or np.any(assigned[:current] < 0) or np.any(assigned[current:] >= 0):
                    raise ValueError("the native state did not follow the registered vertex order")
                command = witness.action() if arm == ARMS[0] else oracle.action(assigned[:current])
                _, outcome = world.step(command)
                if outcome.done:
                    break
            if not outcome.done or environment.blocked or world.spent > oracle.size + 1:
                raise ValueError("the oracle violated the registered command interface")
            if mode == "stationary" and outcome.reward != 1.0:
                raise ValueError("the deterministic solver did not attain the exact optimum")
            yield dict(family=FAMILY, regime=mode, draw=draw, arm=arm, expected_oracle=expected,
                       return_value=outcome.reward, steps=world.spent, color_count=oracle.original_optimum)
        finally:
            environment.close()


def study(shard, output):
    lock()
    rows = [r for draw, mode in product(DRAWS[shard::SHARDS], REGIMES) for r in trial(draw, mode)]
    floor = FAMILIES[FAMILY].baseline
    cells = []
    for mode, arm in product(REGIMES, ARMS):
        group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        normalized = [(r["expected_oracle"] - floor) / (1 - floor) for r in group]
        tail = .05 / (2 * len(REGIMES))
        cells.append(dict(family=FAMILY, regime=mode, arm=arm, draws=len(group),
                          exact_mean=mean(r["expected_oracle"] for r in group),
                          expected_lower=floor + (1 - floor) * lower_mean(normalized, tail),
                          expected_upper=1 - (1 - floor) * lower_mean([1 - value for value in normalized], tail),
                          realized_mean=mean(r["return_value"] for r in group),
                          mean_steps=mean(r["steps"] for r in group)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "coloring-stochastic-oracle.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.shard, args.output)
