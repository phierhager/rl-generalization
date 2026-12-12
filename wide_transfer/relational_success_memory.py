"""Learn paired-coordinate readouts from repeated public motion before fitting feedback."""

import argparse
from itertools import combinations, product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Representation
from wide_transfer.available_feedback_panel import AvailableEpisodes
from wide_transfer.core import episode, select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.equilibrium_feedback_development import REGIMES, WORLDS as NUMERICAL_TASKS
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.feedback_distillation_development import NearestFeedback
from wide_transfer.foraging_public_witness import PublicForage
from wide_transfer.public_readout_development import PublicVector, assess, expose_public
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.structured_decisions import build_bank
from wide_transfer.success_reuse_development import demonstrations
from wide_transfer.transport_learner import CheckedTrials


WORLDS = {"level_foraging": AvailableEpisodes, **{name: NUMERICAL_TASKS[name] for name in ("reacher", "ball_in_cup")}}
ARMS = ("ordinary", "raw_memory", "matched_pca", "relative_memory")
SOURCES = ("exploration", "public_demo")
DRAWS = range(1057500, 1057508)
SHARDS = 4
SMOKE = 1057560
MAX_PAIRS = 8


def paired_readout(trials, fallback):
    motion = [[], []]
    states = []
    for number, trial in enumerate(trials):
        observed = trial.observation
        for _, command, outcome in trial.trace:
            successor = outcome.observation
            if command != fallback and isinstance(observed, PublicVector) and isinstance(successor, PublicVector):
                width = len(observed.public) // 2
                current, after = observed.public[:width], successor.public[:width]
                if np.isfinite(current).all() and np.isfinite(after).all():
                    states.append(current)
                    motion[number % 2].append(after - current)
            observed = successor
    if min(map(len, motion)) < 32:
        return (), None, None
    states = np.asarray(states)
    dimension = states.shape[1]
    if not 2 <= dimension <= 64:
        return (), None, None
    directions = np.eye(dimension)
    spread = np.maximum(np.quantile(states, .9, axis=0) - np.quantile(states, .1, axis=0), .025)
    groups = [np.asarray(moves) for moves in motion]
    candidates = []
    for first, second in combinations(range(dimension), 2):
        checks = []
        for moves in groups:
            pair = moves[:, [first, second]]
            both = (np.abs(pair) > .025).all(axis=1)
            if both.sum() < 12:
                break
            selected = pair[both]
            ratio = np.square(selected[:, 0] - selected[:, 1]).sum() / np.square(selected).sum()
            checks.append(float(ratio))
        difference = states[:, first] - states[:, second]
        if len(checks) == 2 and max(checks) <= .30 and np.std(difference) >= .10 * min(spread[first], spread[second]):
            candidates.append((max(checks), first, second))
    paired, occupied = [], set()
    for _, first, second in sorted(candidates):
        if first not in occupied and second not in occupied:
            paired.append((first, second))
            occupied.update((first, second))
            if len(paired) == MAX_PAIRS:
                break
    if not paired:
        return (), None, None

    relative = [directions[first] - directions[second] for first, second in paired]
    relative.extend(directions[index] for index in range(dimension) if index not in occupied)
    _, _, basis = np.linalg.svd((states - states.mean(axis=0)) / spread, full_matrices=False)
    pca = basis[:len(relative)].T / spread[:, None]
    return tuple(paired), np.asarray(relative).T, pca


class ProjectedMemory(NearestFeedback):
    def __init__(self, samples, fallback, projection):
        self.projection = projection
        super().__init__(samples, fallback, history=True)

    def readouts(self, current, previous):
        visible = np.asarray([obs.public for obs in current])
        dimension = self.projection.shape[0]
        return np.column_stack((visible[:, :dimension] @ self.projection, visible[:, dimension:] @ self.projection))


class Demonstrator:
    representation = Representation()

    def __init__(self, mode, seed, fallback):
        self.mode, self.seed, self.fallback = mode, seed, fallback
        self.guards, self.table = {}, {}

    def action(self, context, remaining, abort=False):
        return self.fallback if abort or remaining <= 1 else self.policy.action(context[0])

    def reset(self, index):
        self.policy = PublicForage(self.mode, f"{self.seed}:{index}", use_geometry=True)


def public_demonstrations(make, family, mode, seed):
    environment = expose_public(make(family, mode, 0, f"public-demonstrations:{seed}"))
    try:
        world = CheckedTrials(environment)
        size = world.interface.horizon + 1
        controller = Demonstrator(mode, seed, world.interface.fallback)
        trials = []
        while world.spent + size <= BUDGET.fit // 2:
            controller.reset(len(trials))
            trials.append(episode(world, BUDGET.fit // 2, controller))
        if environment.blocked:
            raise ValueError("the public demonstrator used a command outside the protected catalogue")
        return trials
    finally:
        environment.close()


def compare(family, mode, draw, source):
    make = WORLDS[family]
    seed = f"relational-success:{family}:{draw}"
    training = expose_public(make(family, mode, 0, f"training:{seed}"))
    try:
        world = CheckedTrials(training)
        interface = world.interface
        floor, fallback = interface.fixed_retreat, interface.fallback
        fit = ReplanningFit(interface, f"learner:{seed}", floor, previous={}, archives={})
        fit.advance(world, BUDGET.fit, BUDGET.fit)
        bank = build_bank(fit)
        # Representation discovery uses a different group of episodes from successful-policy fitting.
        paired, relative, pca = paired_readout(fit.trials[::2], fallback)
        if training.blocked or world.spent != BUDGET.fit:
            raise ValueError("the representation comparison exceeded its matched protected budget")
    finally:
        training.close()

    labeled = fit.trials[1::2] if source == "exploration" else public_demonstrations(make, family, mode, seed)
    _, samples, successes = demonstrations(labeled, floor, fallback, seed)
    memories = {}
    if samples and isinstance(samples[0][0], PublicVector):
        memories["raw_memory"] = DeadlineController(NearestFeedback(samples, fallback, history=True))
        for name, encoding in (("matched_pca", pca), ("relative_memory", relative)):
            memories[name] = (DeadlineController(ProjectedMemory(samples, fallback, encoding))
                              if encoding is not None else memories["raw_memory"])
    for arm in ARMS:
        options = dict(bank, success_feedback=memories.get(arm, bank["compact"]))
        screening = expose_public(make(family, mode, 0, f"screening:{seed}"))
        try:
            selected, _ = select(CheckedTrials(screening), options, BUDGET.screen)
            if screening.blocked:
                raise ValueError("the representation comparison tried an invalid command")
        finally:
            screening.close()
        value, _, approved, trials = assess(make, family, mode, seed, options[selected])
        yield dict(family=family, regime=mode, source=source, draw=draw, arm=arm, relations=len(paired), labeled_actions=len(samples),
                   successes=successes, memory_offered=arm in memories, memory_selected=arm in memories and selected == "success_feedback",
                   approved=approved, value=value, released=value if approved else floor,
                   paid_loss=any(trial.returned < floor for trial in trials))


def study(family, source, shard, output, smoke):
    if source == "public_demo" and family != "level_foraging":
        raise ValueError("the public demonstration comparison is registered for LevelBasedForaging")
    modes = ("stationary",) if smoke else REGIMES
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for draw, mode in product(draws, modes) for row in compare(family, mode, draw, source)]
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        cells.append(dict(family=family, source=source, regime=mode, arm=arm, draws=len(group),
                          **{f: sum(r[f] for r in group) for f in ("memory_offered", "memory_selected", "approved", "paid_loss")},
                          **{f: mean(r[f] for r in group) for f in ("relations", "labeled_actions", "successes", "value", "released")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "relational-success-memory.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--source", choices=SOURCES, default="exploration")
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
