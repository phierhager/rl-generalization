"""Test whether checked local effects can direct sparse-reward exploration."""

import argparse
from collections import Counter, deque
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.experiment import identifier
from online_study.learning import Representation
from wide_transfer.core import episode, select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.local_patch_development import WORLDS, models, transitions
from wide_transfer.local_patch_effects import fit_local, key, patch_indices, unique
from wide_transfer.program_bank_development import checked
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.spatial_controller import ExpectedBoard, ExpectedGain, SpatialController, UnusedCost
from wide_transfer.spatial_fit import observed_goals
from wide_transfer.spatial_search import StructuredSearch, view
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_replanning import verify_replanning


ARMS = ("existing_exploration", "board_frontier", "local_frontier")
REGIMES = ("stationary", "actions")
DRAWS = range(900340, 900346)
SHARDS = 3
INITIAL = BUDGET.fit // 2
BATCH = 1024
MAX_DEPTH = 14
MAX_STATES = 512
RESETS = 24


def descriptors(effect, action, board, shape):
    if effect is None:
        return ()
    result = []
    for rule in effect.templates:
        center = unique(board, rule.marker)
        if center is not None:
            indices = patch_indices(center, shape, rule.offsets)
            result.append((action, rule.marker, rule.offsets, key(board, indices)))
    return tuple(result)


class Reachable:
    def __init__(self, shape, actions, effects, trials):
        self.shape, self.actions, self.effects = shape, actions, effects
        self.cache = {}
        self.visits, self.local_visits = Counter(), Counter()
        for trial in trials:
            self.observe(trial)

    def observe(self, trial):
        token = trial.observation
        for _, command, result in trial.trace:
            board = view(token)
            token = result.observation
            if board is None or board.shape != self.shape or command not in self.actions:
                continue
            flat = board.ravel()
            self.visits[flat.tobytes(), command] += 1
            self.local_visits.update(descriptors(self.effects.get(command), command, flat, self.shape))

    def nodes(self, board):
        initial = board.tobytes()
        if initial in self.cache:
            return self.cache[initial]
        queue = deque(((board, ()),))
        seen = {initial}
        expanded = []
        while queue:
            current, path = queue.popleft()
            options = {action: descriptors(self.effects.get(action), action, current, self.shape) for action in self.actions}
            expanded.append((current.tobytes(), path, options))
            if len(path) == MAX_DEPTH:
                continue
            for action, model in self.effects.items():
                if len(seen) == MAX_STATES:
                    break
                prediction, valid = model.predict(current)
                state = prediction.tobytes()
                if valid and state not in seen:
                    seen.add(state)
                    queue.append((prediction, (*path, (action, prediction))))
        if len(self.cache) == 16:
            self.cache.clear()
        self.cache[initial] = tuple(expanded)
        return self.cache[initial]

    def plan(self, start, local, remaining):
        best_score, selected = None, ()
        for state, path, options in self.nodes(start.ravel()):
            if len(path) + 1 >= remaining:
                continue
            for action, contexts in options.items():
                count = self.visits[state, action]
                support = min(self.local_visits[context] for context in contexts) if local and contexts else count
                score = (support > 0, (1 + support) * (1 + len(path)), count, len(path))
                if best_score is None or score < best_score:
                    best_score, selected = score, (*path, (action, None))
        return selected


class GuardedProbe:
    representation = Representation()

    def __init__(self, graph, interface, local):
        self.graph, self.local = graph, local
        self.horizon, self.fallback, self.floor = interface.horizon, interface.fallback, interface.fixed_retreat
        self.guards, self.table = {}, {}
        self.commands = ()

    def action(self, context, remaining, abort=False):
        self.guards.clear()
        if abort or remaining <= 1:
            return self.fallback
        if remaining == self.horizon:
            board = view(context[0])
            self.commands = self.graph.plan(board, self.local, remaining) if board is not None and board.shape == self.graph.shape else ()
        if not self.commands:
            return self.fallback
        (action, predicted), *self.commands = self.commands
        if predicted is not None:
            expected = ExpectedBoard(predicted, self.graph.shape)
            self.guards[context, action] = expected, ExpectedGain(self.floor, False), UnusedCost()
        return action


def make_graph(fit, shape, actions):
    discovery, verification = (transitions(fit.trials[fold::2], shape, actions) for fold in range(2))
    effects = models(shape, actions, discovery, verification, fit_local)
    return Reachable(shape, actions, effects, fit.trials) if effects else None


def verified_prefix(trials):
    return identifier([(int(trial.observation), [(command, int(result.observation), result.reward) for _, command, result in trial.trace])
                       for trial in trials])


def acquire(make, family, mode, seed, arm):
    environment = make(family, mode, 0, f"training:{seed}")
    try:
        world = CheckedTrials(environment)
        interface = world.interface
        if not interface.can_preserve_retreat:
            raise ValueError("frontier probes require the registered outcome floor")
        floor = interface.fixed_retreat
        fit = ReplanningFit(interface, f"learner:{seed}", floor, previous={}, archives={})
        fit.advance(world, INITIAL, INITIAL)
        prefix, before = verified_prefix(fit.trials), len(fit.trials)
        shape = next((board.shape for trial in fit.trials if (board := view(trial.observation)) is not None), None)
        actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback}))
        probes, alarms = 0, 0
        for cutoff in range(INITIAL + BATCH, BUDGET.fit + 1, BATCH):
            graph = make_graph(fit, shape, actions) if arm != "existing_exploration" and shape is not None else None
            if graph is not None:
                policy = DeadlineController(GuardedProbe(graph, interface, arm == "local_frontier"))
                probe_end = cutoff - BATCH // 2
                while world.spent + min(MAX_DEPTH + 3, interface.horizon + 1) <= probe_end:
                    trace = episode(world, probe_end, policy)
                    graph.observe(trace)
                    learn_trial(fit, trace, interface.fallback)
                    probes += 1
                    alarms += trace.alarm is not None
            fit.advance(world, cutoff, cutoff - world.spent)
        if world.spent != BUDGET.fit or environment.blocked:
            raise ValueError("a frontier comparison violated its matched interaction budget")
        bank = build_bank(fit)
        graph = make_graph(fit, shape, actions) if shape is not None else None
        goals = observed_goals(fit.trials, shape, floor) if graph is not None else ()
        if goals:
            search = StructuredSearch(graph.effects, shape, goals)
            bank["local_effects"] = DeadlineController(SpatialController(search, interface.horizon, interface.fallback, floor))
        later = fit.trials[before:]
        return bank, interface, dict(prefix=prefix, fit_steps=world.spent, frontier_episodes=probes, prediction_alarms=alarms,
                                     initial_rewards=sum(t.returned > floor for t in fit.trials[:before]),
                                     later_rewards=sum(t.returned > floor for t in later),
                                     later_states=len({int(result.observation) for trial in later for _, _, result in trial.trace}),
                                     local_proposal=bool(goals))
    finally:
        environment.close()


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"local-frontier:{family}:{draw}"
    source = None
    for arm in ARMS:
        bank, interface, trace = acquire(make, family, mode, seed, arm)
        source = source or trace["prefix"]
        if trace["prefix"] != source:
            raise ValueError("the exploration arms saw different episodes before their intervention")
        screening = make(family, mode, 0, f"screen:{seed}")
        try:
            selected, _ = select(CheckedTrials(screening), bank, BUDGET.screen)
        finally:
            screening.close()
        policy = bank[selected]
        audit = make(family, mode, 0, f"audit:{seed}")
        try:
            approved = checked(audit, policy)
        finally:
            audit.close()
        scoring = make(family, mode, 0, f"score:{seed}")
        try:
            checked_scoring = CheckedTrials(scoring)
            value = mean(episode(checked_scoring, checked_scoring.spent + interface.horizon + 1, policy).returned
                         for _ in range(RESETS))
        finally:
            scoring.close()
        yield dict(family=family, regime=mode, draw=draw, arm=arm, selected=selected, value=value, approved=approved,
                   released=value if approved else interface.fixed_retreat, **trace)


def study(family, shard, output):
    verify_replanning()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                              approved=sum(row["approved"] for row in group),
                              **{field: mean(row[field] for row in group) for field in
                                 ("initial_rewards", "later_rewards", "later_states", "frontier_episodes", "prediction_alarms", "released")}))
    write_csv(output / "local-frontier.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
