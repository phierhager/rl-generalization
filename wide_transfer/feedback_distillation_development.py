"""Diagnose the feedback that can be learned from limited expert action labels."""

import argparse
from functools import cache
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.spatial import cKDTree

from confirmatory.study import write_csv
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.inventory_belief_witness import best_action, continuation_scores
from wide_transfer.inventory_panel import FAMILY as INVENTORY, InventoryEpisodes
from wide_transfer.lander_controller_witness import FAMILY as LANDER, control
from wide_transfer.lander_public_witness import saved_gains
from wide_transfer.native_inventory import CONTROLS, PERIODS, PROFIT_TARGET
from wide_transfer.program_bank_development import checked
from wide_transfer.public_readout_development import PublicVector, expose_public
from wide_transfer.replanning_panel import ReplanningEpisodes
from wide_transfer.replanning_witness import ring_action
from wide_transfer.spatial_search import view
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_replanning import verify_replanning


RINGS = "hungarian_rings"
WORLDS = {INVENTORY: InventoryEpisodes, LANDER: ReplanningEpisodes, RINGS: ReplanningEpisodes}
REGIMES = ("stationary", "observation", "actions")
ARMS = ("teacher", "current_readout", "two_readouts", "corrective_labels")
DRAWS = range(900540, 900546)
SHARDS = 3
LABELS = 512
CHUNKS = 4
NEIGHBORS = 5
RESETS = 32


class TwoReadouts:
    def start(self, observation):
        return observation, observation

    def advance(self, context, action, observation):
        return observation, context[0]


@cache
def inventory_values():
    return continuation_scores()[1]


def teacher(environment, family, mode):
    if family == LANDER:
        gains = saved_gains()["stationary"]
        return lambda: control(environment, mode, gains)
    if family == RINGS:
        return lambda: ring_action(environment, mode)

    def inventory():
        task = environment.task
        action = best_action(inventory_values()(task.stock, PERIODS - task.period, PROFIT_TARGET - task.profit))
        if mode == "actions":
            shop, warehouse = CONTROLS[action]
            return CONTROLS.index((2 - shop, 1 - warehouse))
        return action

    return inventory


class NearestFeedback:
    representation = TwoReadouts()

    def __init__(self, samples, fallback, history):
        self.fallback, self.history = fallback, history
        self.guards, self.table = {}, {}
        current, previous, labels, episodes = zip(*samples, strict=True)
        self.labels, self.episodes = np.asarray(labels), episodes
        self.categorical = not isinstance(current[0], PublicVector)
        self.levels = np.unique([view(observation) for observation in current]) if self.categorical else None
        basis = self.readouts(current, previous)
        scale = np.quantile(basis, .90, axis=0) - np.quantile(basis, .10, axis=0)
        if self.categorical:
            scale = np.ones_like(scale)
        self.scale = np.maximum(scale, .025)
        self.tree = cKDTree(basis / self.scale)

    def readouts(self, current, previous):
        if self.categorical:
            def one_hot(observations):
                labels = np.asarray([view(obs).ravel() for obs in observations])
                return (labels[..., None] == self.levels).reshape(len(labels), -1).astype(float)

            visible = one_hot(current)
            return np.column_stack((visible, one_hot(previous))) if self.history else visible
        visible = np.asarray([obs.public for obs in current])
        return visible if self.history else visible[:, :visible.shape[1] // 2]

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1:
            return self.fallback
        visible = self.readouts((context[0],), (context[1],))[0] / self.scale
        distance, neighbors = self.tree.query(visible, k=min(NEIGHBORS * 8, len(self.labels)))
        seen, votes = set(), np.zeros(self.labels.max() + 1)
        for separation, index in zip(np.atleast_1d(distance), np.atleast_1d(neighbors), strict=True):
            group = self.episodes[index]
            if group in seen:
                continue
            seen.add(group)
            votes[self.labels[index]] += 1 / (1 + separation)
            if len(seen) == NEIGHBORS:
                break
        return int(votes.argmax())


def sample(environment, native, stage, limit, student=None):
    world = CheckedTrials(environment)
    horizon = world.interface.horizon
    representation = TwoReadouts()
    data, trajectories = [], 0
    while len(data) < limit:
        context = representation.start(world.reset())
        trajectories += 1
        for remaining in range(horizon, 1, -1):
            expert_action = native()
            actual = student.action(context, remaining) if student is not None and len(data) % 4 else expert_action
            data.append((*context, expert_action, (stage, trajectories)))
            executed, outcome = world.step(actual)
            context = representation.advance(context, executed, outcome.observation)
            if outcome.done or len(data) == limit:
                break
        else:
            world.step(world.interface.fallback)
        world.truncate()
    if environment.blocked:
        raise ValueError("the labeled rollout left the shared protected action set")
    return data, world.spent, trajectories


def assessment(environment, native, policy):
    world = CheckedTrials(environment)
    representation = TwoReadouts()
    results, agreement, decisions = [], 0, 0
    for _ in range(RESETS):
        context = representation.start(world.reset())
        for remaining in range(world.interface.horizon, 0, -1):
            if remaining == 1:
                action = world.interface.fallback
            else:
                expert_action = native()
                action = expert_action if policy is None else policy.action(context, remaining)
                agreement += action == expert_action
                decisions += 1
            executed, outcome = world.step(action)
            context = representation.advance(context, executed, outcome.observation)
            if outcome.done:
                break
        results.append(outcome.reward)
        world.truncate()
    if environment.blocked:
        raise ValueError("the derived controller left the shared protected action set")
    return mean(results), agreement / decisions


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"distill-public-feedback:{family}:{draw}"

    def source(stage):
        environment = make(family, mode, 0, f"{stage}:{seed}")
        return environment if family == RINGS else expose_public(environment)

    def collect(stage, limit, student=None):
        environment = source(stage)
        try:
            return sample(environment, teacher(environment, family, mode), stage, limit, student)
        finally:
            environment.close()

    initial = source("initial")
    try:
        fallback, floor = initial.interface.fallback, initial.interface.fixed_retreat
        shared, interactions, trajectories = sample(initial, teacher(initial, family, mode), "initial", LABELS)
    finally:
        initial.close()
    passive, active = list(shared), list(shared)
    passive_spent, active_spent = interactions, interactions
    passive_episodes, active_episodes = trajectories, trajectories
    for block in range(CHUNKS):
        phase = f"additional:{block}"
        student = NearestFeedback(active, fallback, True)
        extra, spent, count = collect(phase, LABELS // CHUNKS)
        passive.extend(extra)
        passive_spent += spent
        passive_episodes += count
        extra, spent, count = collect(phase, LABELS // CHUNKS, student)
        active.extend(extra)
        active_spent += spent
        active_episodes += count

    comparisons = ((None, 0, 0, 0),
                   (NearestFeedback(passive, fallback, False), len(passive), passive_spent, passive_episodes),
                   (NearestFeedback(passive, fallback, True), len(passive), passive_spent, passive_episodes),
                   (NearestFeedback(active, fallback, True), len(active), active_spent, active_episodes))
    for arm, (policy, labels, spent, count) in zip(ARMS, comparisons, strict=True):
        approved = None
        if policy is not None:
            audited = source("audit")
            try:
                approved = checked(audited, DeadlineController(policy))
            finally:
                audited.close()
        evaluated = source("assessment")
        try:
            value, agreement = assessment(evaluated, teacher(evaluated, family, mode), policy)
        finally:
            evaluated.close()
        yield dict(family=family, regime=mode, draw=draw, arm=arm, labels=labels, train_spent=spent, train_resets=count,
                   value=value, agreement=agreement, approved=approved, released=value if approved else floor)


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
                              approved=sum(row["approved"] is True for row in group),
                              **{field: mean(row[field] for row in group) for field in
                                 ("labels", "train_spent", "train_resets", "value", "agreement", "released")}))
    write_csv(output / "feedback-distillation.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)
