"""Check whether inferred assignment constraints support composition on new resets."""

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Representation
from wide_transfer.core import select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.equilibrium_feedback_development import WORLDS as NUMERICAL
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.partial_repair_panel import PartialRepairEpisodes
from wide_transfer.public_readout_development import PublicVector, assess, collect, expose_public
from wide_transfer.relative_feedback_native_panel import NativeEpisodes
from wide_transfer.structured_decisions import build_bank
from wide_transfer.transport_learner import CheckedTrials


WORLDS = {"sudoku": NativeEpisodes, "graph_coloring": PartialRepairEpisodes, "ball_in_cup": NUMERICAL["ball_in_cup"]}
REGIMES = ("stationary", "dynamics", "objective", "observation", "actions")
ARMS = ("ordinary", "local_constraints", "complete_assignment", "permuted_constraints")
DRAWS = range(1057700, 1057708)
SHARDS = 4
SMOKE = 1057760
MINIMUM = 8
SEARCH_LIMIT = 4096


def read(observation):
    if isinstance(observation, PublicVector):
        return observation.public[:len(observation.public) // 2]
    return None


@dataclass(frozen=True)
class Records:
    before: np.ndarray
    after: np.ndarray
    commands: np.ndarray
    valid: np.ndarray
    starts: np.ndarray


def records(trials, actions, floor):
    groups, starts = [[], [], []], [[], [], []]
    for index, trial in enumerate(trials):
        group = index % len(groups)
        current = read(trial.observation)
        if current is not None:
            starts[group].append(current)
        for _, action, outcome in trial.trace:
            after = read(outcome.observation)
            if current is not None and after is not None and action in actions:
                groups[group].append((current, after, actions.index(action), not outcome.done or outcome.reward > floor))
            current = after
    if min(map(len, groups)) < 4 * MINIMUM or min(map(len, starts)) < MINIMUM:
        return ()
    return tuple(Records(*(np.asarray(column) for column in zip(*group, strict=True)), np.asarray(initial))
                 for group, initial in zip(groups, starts, strict=True))


@dataclass(frozen=True)
class Layout:
    slots: np.ndarray
    blank: int
    labels: np.ndarray

    def board(self, values):
        symbols = values[self.slots]
        alphabet = (*self.labels, self.blank)
        if not np.isin(symbols, alphabet).all():
            return None
        return symbols.astype(int)


def write_labels(data, slots, blank):
    before, after = data.before[:, slots], data.after[:, slots]
    empty = before == blank
    changed = before != after
    rows = np.flatnonzero(data.valid & changed.any(axis=1))
    next_slot = empty[rows].argmax(axis=1)
    fits = (empty[rows].any(axis=1) & (changed[rows].sum(axis=1) == 1)
            & changed[rows, next_slot] & (after[rows, next_slot] != blank))
    return rows, after[rows, next_slot], fits


def fit_layout(groups, actions):
    first = groups[0]
    width = first.before.shape[1]
    if width > 256:
        return None
    states = np.vstack((first.starts, first.before, first.after[first.valid]))
    plausible = states[np.isfinite(states) & (states == np.floor(states))]
    blanks = np.unique(plausible[~np.isin(plausible, actions)])
    if len(blanks) > 32:
        return None
    candidates = []
    for blank in blanks:
        counts = np.stack([(states == symbol).sum(axis=0) for symbol in actions])
        filled = counts.sum(axis=0)
        missing = (states == blank).sum(axis=0)
        slots = np.flatnonzero((filled + missing == len(states)) & (missing >= MINIMUM) & ((counts > 0).sum(axis=0) >= 3))
        if not 3 <= len(slots) <= 100:
            continue
        rows, labels, fits = write_labels(first, slots, blank)
        mapping = np.zeros(len(actions), dtype=int)
        for command in range(len(actions)):
            match = (first.commands[rows] == command) & fits
            counts = (labels[match, None] == actions).sum(axis=0)
            if counts.max() < 3:
                break
            mapping[command] = actions[counts.argmax()]
        else:
            if len(set(mapping)) != len(actions):
                continue
            checks = []
            for group in groups:
                eligible, assigned, sequential = write_labels(group, slots, blank)
                correct = sequential & (mapping[group.commands[eligible]] == assigned)
                if len(eligible) < 2 * MINIMUM or correct.mean() < .80 or not (np.bincount(group.commands[eligible[correct]], minlength=len(actions)) >= 2).all():
                    break
                checks.append(float(correct.mean()))
            if len(checks) == len(groups):
                candidates.append((min(checks) * len(slots), Layout(slots, int(blank), mapping), min(checks)))
    if not candidates:
        return None
    _, layout, agreement = max(candidates, key=lambda candidate: candidate[0])
    return layout, agreement


@dataclass(frozen=True)
class Constraints:
    static: np.ndarray | None = None
    offset: int | None = None

    def graph(self, values, size):
        if self.offset is None:
            return self.static
        links = values[..., self.offset:self.offset + size * size].reshape((*values.shape[:-1], size, size))
        transpose = links.swapaxes(-1, -2)
        # Unknown pairs are treated as constraints for a proposed assignment.
        edges = (links == 1) | (transpose == 1) | ((links < 0) & (transpose < 0))
        edges[..., np.arange(size), np.arange(size)] = False
        return edges


def graph_options(groups, layout):
    observed = groups[0].starts[:, layout.slots]
    size = len(layout.slots)
    occupied = (observed != layout.blank).astype(int)
    overlap = occupied.T @ occupied
    coincidences = np.zeros_like(overlap)
    for label in layout.labels:
        same = (observed == label).astype(int)
        coincidences += same.T @ same
    edge = (overlap >= 2 * MINIMUM) & (coincidences == 0)
    np.fill_diagonal(edge, False)
    if edge.any():
        yield Constraints(static=edge)

    for offset in range(groups[0].before.shape[1] - size * size + 1):
        values = groups[0].starts[:32, offset:offset + size * size].reshape((-1, size, size))
        transpose = values.swapaxes(-1, -2)
        known = (values >= 0) & (transpose >= 0)
        diagonal = values[:, np.arange(size), np.arange(size)]
        if (np.isin(values, (-1, 0, 1)).all() and (values == 1).any() and (diagonal <= 0).all()
                and np.all(values[known] == transpose[known])):
            yield Constraints(offset=offset)


def graph_accuracy(layout, model, data):
    before, after = data.before[:, layout.slots], data.after[:, layout.slots]
    empty = before == layout.blank
    observed = empty.any(axis=1) & (~data.valid | (before != after).any(axis=1))
    if min((observed & data.valid).sum(), (observed & ~data.valid).sum()) < MINIMUM:
        return None
    state = before[observed]
    positions = empty[observed].argmax(axis=1)
    values = layout.labels[data.commands[observed]]
    graph = model.graph(data.before[observed], len(layout.slots))
    adjacent = graph[positions] if graph.ndim == 2 else graph[np.arange(len(positions)), positions]
    usable = ~(adjacent & (state == values[:, None])).any(axis=1)
    valid = data.valid[observed]
    return float((usable[valid].mean() + (~usable[~valid]).mean()) / 2)


def fit_constraints(groups, layout):
    ranked = [(model, graph_accuracy(layout, model, groups[0])) for model in graph_options(groups, layout)]
    eligible = [(model, score) for model, score in ranked if score is not None and score >= .70]
    if not eligible:
        return None
    selected, _ = max(eligible, key=lambda pair: pair[1])
    checked = [graph_accuracy(layout, selected, group) for group in groups[1:]]
    if any(score is None or score < .70 for score in checked):
        return None
    return selected, min(checked)


def supported_labels(count, state, neighbors):
    return [label for label in range(count) if all(state[other] != label for other in neighbors)]


def complete(state, graph, size):
    neighbors = [np.flatnonzero(row).tolist() for row in graph]
    domains = (1 << size) - 1
    initial = [domains if label < 0 else 1 << label for label in state]
    for vertex, label in enumerate(state):
        if label >= 0:
            for other in neighbors[vertex]:
                if state[other] == label:
                    return None
                if state[other] < 0:
                    initial[other] &= ~(1 << label)
    calls = 0

    def fill(board, allowed, pending, counts):
        nonlocal calls
        calls += 1
        if calls > SEARCH_LIMIT:
            return None
        if not pending:
            return board
        vertex = min(pending, key=lambda index: (allowed[index].bit_count(), index))
        options = [label for label in range(size) if allowed[vertex] & (1 << label)]
        remainder = pending - {vertex}
        for label in sorted(options, key=lambda value: (-counts[value], value)):
            next_board, next_allowed, next_counts = board.copy(), allowed.copy(), counts.copy()
            next_board[vertex] = label
            next_counts[label] += 1
            for other in neighbors[vertex]:
                next_allowed[other] &= ~(1 << label)
            if all(next_allowed[index] for index in remainder):
                if (result := fill(next_board, next_allowed, remainder, next_counts)) is not None:
                    return result
        return None

    counts = [state.count(value) for value in range(size)]
    pending = {index for index, value in enumerate(state) if value < 0}
    return fill(state, initial, pending, counts)


class AssignmentPolicy:
    representation = Representation()

    def __init__(self, layout, constraints, actions, fallback, horizon, exhaustive, permutation):
        self.layout, self.constraints = layout, constraints
        self.actions, self.fallback, self.horizon = actions, fallback, horizon
        self.exhaustive, self.permutation = exhaustive, permutation
        self.lookup = {label: index for index, label in enumerate(layout.labels)}
        self.plan, self.links = None, None
        self.table, self.guards = {}, {}

    def action(self, context, remaining, abort=False):
        values = read(context[0])
        if abort or remaining <= 1 or values is None:
            return self.fallback
        observed = self.layout.board(values)
        if observed is None or (observed != self.layout.blank).all():
            return self.fallback
        state = [self.lookup.get(symbol, -1) for symbol in observed]
        index = state.index(-1)
        graph = self.constraints.graph(values, len(state))
        if self.permutation is not None:
            graph = graph[np.ix_(self.permutation, self.permutation)]
        if self.exhaustive:
            changed = self.links is None or not np.array_equal(graph, self.links)
            incompatible = self.plan is None or any(symbol >= 0 and symbol != planned for symbol, planned in zip(state, self.plan, strict=True))
            if remaining == self.horizon or changed or incompatible:
                self.plan, self.links = complete(state, graph, len(self.actions)), graph.copy()
            return self.fallback if self.plan is None else self.actions[self.plan[index]]
        options = supported_labels(len(self.actions), state, np.flatnonzero(graph[index]))
        return self.actions[max(options, key=state.count)] if options else self.fallback


def compare(family, mode, draw):
    make = WORLDS[family]
    seed = f"assignment-constraints:{family}:{draw}"
    fit, interface, spent = collect(make, family, mode, seed)
    actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback}))
    floor, fallback = interface.fixed_retreat, interface.fallback
    bank = build_bank(fit)
    samples = records(fit.trials, actions, floor)
    layout = fit_layout(samples, np.asarray(actions)) if samples else None
    inferred = fit_constraints(samples, layout[0]) if layout else None
    shuffled = list(range(len(layout[0].slots))) if layout else []
    Random(f"constraint-control:{seed}").shuffle(shuffled)
    for arm in ARMS:
        candidate = None
        if arm != "ordinary" and inferred:
            candidate = DeadlineController(AssignmentPolicy(layout[0], inferred[0], actions, fallback, interface.horizon,
                                                             arm != "local_constraints", shuffled if arm == "permuted_constraints" else None))
        choices = dict(bank, assignment=candidate if candidate is not None else bank["compact"])
        screening = expose_public(make(family, mode, 0, f"screening:{seed}"))
        try:
            selected, _ = select(CheckedTrials(screening), choices, BUDGET.screen)
            if screening.blocked:
                raise ValueError("a proposed assignment used a command outside the protected catalogue")
        finally:
            screening.close()
        payout, _, approved, scored = assess(make, family, mode, seed, choices[selected])
        yield dict(family=family, regime=mode, draw=draw, arm=arm, training=spent,
                   training_rewards=sum(trial.returned > floor for trial in fit.trials),
                   slots=len(layout[0].slots) if layout else 0, write_agreement=layout[1] if layout else None,
                   constraints="visible" if inferred and inferred[0].offset is not None else "static" if inferred else "none",
                   legal_accuracy=inferred[1] if inferred else None, offered=candidate is not None,
                   selected=candidate is not None and selected == "assignment", approved=approved,
                   payout=payout, released=payout if approved else floor, paid_loss=any(trial.returned < floor for trial in scored))


def study(family, shard, output, smoke):
    modes = ("stationary", "observation") if smoke else REGIMES
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for draw, mode in product(draws, modes) for row in compare(family, mode, draw)]
    summaries = []
    for mode, arm in product(modes, ARMS):
        group = [row for row in rows if (row["regime"], row["arm"]) == (mode, arm)]
        summaries.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                              **{name: sum(r[name] for r in group) for name in ("offered", "selected", "approved", "paid_loss")},
                              **{name: mean(r[name] for r in group) for name in ("training_rewards", "slots", "payout", "released")},
                              static=sum(r["constraints"] == "static" for r in group), visible=sum(r["constraints"] == "visible" for r in group)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "assignment-structure.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
