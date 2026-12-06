"""Test persistent, reachable exploration goals in previously evaluated families."""

import argparse
from collections import defaultdict
from heapq import heappop, heappush
from math import exp, log, log1p
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.core import episode, select
from wide_transfer.evidence_budget import BUDGET, audit
from wide_transfer.panel import ExternalEpisodes
from wide_transfer.typed_panel import TypedEpisodes, oracle
from wide_transfer.typed_portfolio import Exploration, PortfolioFit, TypedInterface


FAMILIES = ("mountain_car", "acrobot", "memory", "tiger")
DRAWS = range(700000, 700016)
ARMS = ("typed", "landmarks")


def graphs(explorer, horizon):
    forward, backward = defaultdict(list), defaultdict(list)
    for (state, action), counts in explorer.rows.items():
        total = explorer.counts[state, action]
        continuing = defaultdict(int)
        for (next_state, terminal, _), count in counts.items():
            if not terminal and state != next_state:
                continuing[next_state] += count
        for next_state, count in sorted(continuing.items()):
            cost = log((total + 1) / count) + 1 / horizon
            forward[state].append((next_state, action, cost))
            backward[next_state].append((state, action, cost))
    return forward, backward


def routes(graph, source, horizon):
    """Search reachable observation tokens using measured one-step probabilities."""
    best = {source: (0.0, 0, None)}
    queue = [(0.0, source)]
    while queue:
        cost, here = heappop(queue)
        distance, depth, _ = best[here]
        if cost != distance or depth == horizon - 1:
            continue
        for there, action, price in graph.get(here, ()):
            candidate = cost + price
            current, _, _ = best.get(there, (float("inf"), 0, None))
            if candidate < current and candidate <= 4.0:
                best[there] = candidate, depth + 1, action
                heappush(queue, (candidate, there))
    return best


class LandmarkExploration(Exploration):
    def __init__(self, actions, seed, horizon):
        super().__init__(actions, seed)
        self.horizon = horizon
        self.target = self.plan = None
        self.steps = self.goals = self.reached = 0

    def begin(self):
        super().begin()
        self.steps = 0
        self.target = self.plan = None

    def pursue(self, state):
        forward, backward = graphs(self.compact, self.horizon)
        choices = routes(forward, state, self.horizon)
        del choices[state]
        if choices:
            def value(goal):
                cost, depth, _ = choices[goal]
                novelty = mean(1 / (1 + self.compact.counts[goal, a]) ** 2 for a in self.compact.actions)
                return exp(-cost) * log1p(depth) * novelty

            self.target = max(choices, key=value)
            self.goals += 1
            self.plan = routes(backward, self.target, self.horizon)

    def action(self, state):
        if self.anchored.anchor is None:
            self.anchored.anchor = state
        if self.steps == 0 and self.completed % 3 == 0:
            self.pursue(state)
        self.steps += 1
        if self.target == state:
            self.target = self.plan = None
            self.reached += 1
            return min(self.compact.actions, key=lambda a: self.compact.counts[state, a])
        if self.plan and state in self.plan:
            _, depth, action = self.plan[state]
            if depth <= self.horizon - self.steps:
                return action
        return super().action(state)


def environment(family, seed):
    if family == "tiger":
        return TypedEpisodes(family, "stationary", 0, seed)
    world = ExternalEpisodes(family, "stationary", 0, seed)
    interface = world.interface
    world.interface = TypedInterface(interface.horizon, interface.fallback, interface.protected, interface.deployment)
    return world


def case(family, draw, method):
    seed = f"landmarks:{family}:{draw}"
    world = environment(family, f"fit:{seed}")
    interface = world.interface
    reference = Controller(Representation(), interface.fallback)
    try:
        baseline = episode(world, 2, reference).returned
        model = PortfolioFit(interface, seed, baseline)
        if method == "landmarks":
            actions = (action for action in interface.protected if action != interface.fallback)
            model.explore = LandmarkExploration(tuple(actions), seed, interface.horizon)
        model.advance(world, BUDGET.fit, effort=BUDGET.fit - world.spent)
        success = next((trial.start for trial in model.trials if trial.returned > baseline), None)
        bank = model.bank()
        fit_spent = world.spent
    finally:
        world.close()

    checking = environment(family, f"check:{seed}")
    try:
        name, _ = select(checking, bank, BUDGET.screen)
        proof = audit(checking, bank[name], reference, BUDGET.initial - fit_spent, BUDGET.reference_trials, 1)
    finally:
        checking.close()

    validation = environment(family, f"test:{seed}")
    try:
        values = [episode(validation, validation.spent + interface.horizon + 1, bank[name]).returned for _ in range(32)]
    finally:
        validation.close()
    value = mean(values)
    upper = oracle(family, "stationary")[0] if family == "tiger" else 1.0
    approved = proof["bound"] > 0
    return dict(family=family, draw=draw, method=method, discovered=success is not None, first_success=success,
                states=len(model.explore.compact.states), goals=getattr(model.explore, "goals", 0),
                reached=getattr(model.explore, "reached", 0), approved=approved, value=value,
                gain=(value - baseline) / (upper - baseline) if approved else 0.0,
                harmful=approved and value < baseline, audit_episodes=len(proof["returns"]))


def study(family, output):
    rows = [case(family, draw, arm) for draw in DRAWS for arm in ARMS]
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["method"] == arm]
        summary.append(dict(family=family, method=arm, draws=len(group), discovery=sum(r["discovered"] for r in group),
                            approved=sum(r["approved"] for r in group), gain=mean(r["gain"] for r in group),
                            value=mean(r["value"] for r in group), states=mean(r["states"] for r in group),
                            goals=sum(r["goals"] for r in group), reached=sum(r["reached"] for r in group),
                            harmful=sum(r["harmful"] for r in group)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "landmarks.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.output)
