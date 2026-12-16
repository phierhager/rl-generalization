"""Explore an external predictive graph by planning toward under-sampled decisions."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import file_hash, write_csv, write_json
from online_external_lake import LakeEpisodes, Spec, audit, learn, score
from online_study.__main__ import compressed_records, read_records
from online_study.experiment import Interaction, UNINFORMATIVE, identifier


METHODS = ("uniform", "directed", "frontier")
ENGINEERING_SEEDS = range(421000, 421008)
REWARD_METHODS = ("uniform", "frontier", "reward_guided")
REWARD_ENGINEERING_SEEDS = range(431000, 431008)


class Explorer:
    def __init__(self, actions, seed, reward_guided=False):
        self.actions = tuple(actions)
        self.rng = Random(seed)
        self.reward_guided = reward_guided
        self.states = set()
        self.rows = defaultdict(Counter)
        self.counts = Counter()
        self.observations = 0
        self.planned = -8
        self.policy = {}

    def learn(self, state, action, result):
        self.states.update((state, result.observation))
        self.rows[state, action][result.observation, result.done, result.reward] += 1
        self.counts[state, action] += 1
        self.observations += 1

    def action(self, state):
        unseen = [action for action in self.actions if self.counts[state, action] == 0]
        if unseen:
            return self.rng.choice(unseen)
        if self.observations - self.planned >= 8 or state not in self.policy:
            self.replan()
        return self.policy[state]

    def replan(self):
        states = sorted(self.states)
        indices = {state: index for index, state in enumerate(states)}
        actions = {action: index for index, action in enumerate(self.actions)}
        n_actions = len(actions)
        counts = np.asarray([[self.counts[s, a] for a in self.actions] for s in states])
        local = 1 / (1 + counts) ** 2
        sources, destinations, probabilities, rewards = [], [], [], []
        for (state, action), column in self.rows.items():
            for (successor, done, reward), count in column.items():
                sources.append(indices[state] * n_actions + actions[action])
                destinations.append(len(states) if done else indices[successor])
                probabilities.append(count / self.counts[state, action])
                rewards.append(reward if self.reward_guided else 0.0)
        sources = np.asarray(sources, dtype=np.intp)
        destinations = np.asarray(destinations, dtype=np.intp)
        probabilities = np.asarray(probabilities)
        rewards = np.asarray(rewards)
        continuation = np.zeros(len(states) + 1)
        for _ in range(32):
            successors = probabilities * np.minimum(1.0, rewards + 0.95 * continuation[destinations])
            predicted = np.bincount(sources, weights=successors, minlength=counts.size).reshape(counts.shape)
            utility = local + (1 - local) * predicted
            continuation[:-1] = utility.max(axis=1)
        self.policy = {state: self.actions[index] for state, index in zip(states, utility.argmax(axis=1), strict=True)}
        self.planned = self.observations


def learn_frontier(spec, seed, budget, reward_guided=False):
    environment = LakeEpisodes(spec, f"probe:{seed}")
    try:
        learner = Interaction(environment, seed, UNINFORMATIVE, "uniform", lambda _: None)
        learner.episode(2, "reference", learner.reference)
        explorer = Explorer(learner.active_actions, seed, reward_guided)
        while environment.spent < budget:
            anchor = observation = environment.reset()
            trace = []
            for remaining in range(spec.horizon, 0, -1):
                if environment.spent == budget:
                    break
                action = explorer.action(observation)
                executed, outcome = environment.step(action)
                trace.append((remaining, executed, outcome))
                # The time limit terminates a trial independently of the dynamics.
                observed = outcome._replace(done=outcome.done and remaining > 1)
                explorer.learn(observation, executed, observed)
                observation = outcome.observation
                if outcome.done:
                    break
            environment.truncate()
            learner.learner.learn(anchor, trace)
        policy, forecast = learner.propose()
        rewards_seen = sum(count for row in explorer.rows.values() for (_, _, reward), count in row.items() if reward > 0)
        return policy, forecast, environment.spent, environment.blocked, rewards_seen
    finally:
        environment.close()


def freeze(spec, fit_budget=2048, budget=4096, methods=METHODS):
    root = f"external-frontier:{spec.size}:{spec.seed}"
    arms = {}
    for method in methods:
        rewards_seen = None
        if method in {"frontier", "reward_guided"}:
            policy, forecast, steps, blocked, rewards_seen = learn_frontier(spec, root, fit_budget, method == "reward_guided")
        else:
            policy, forecast, steps, blocked = learn(spec, root, method, fit_budget)
        data = policy.record()
        confirmation = audit(policy, spec, f"confirmation:{root}", budget - steps)
        arms[method] = dict(data=data, sha=identifier(data), forecast=forecast["gain"],
                            fit_steps=steps, blocked=blocked + confirmation["blocked"], audit=confirmation,
                            rewards_seen=rewards_seen)
    return arms


def engineering(output, reward_experiment=False):
    output.mkdir(parents=True, exist_ok=True)
    seeds = REWARD_ENGINEERING_SEEDS if reward_experiment else ENGINEERING_SEEDS
    methods = REWARD_METHODS if reward_experiment else METHODS
    settings = list(product((4, 8), (False, True), seeds))
    path = output / "frozen.jsonl.gz"
    with compressed_records(path) as write:
        for size, slippery, seed in settings:
            spec = Spec(size, slippery, seed, generated=False)
            write(dict(spec=asdict(spec), arms=freeze(spec, methods=methods)))
    write_json(output / "freeze.json", dict(cases=len(settings), hashes={path.name: file_hash(path)}))
    rows = [dict(row, rewards_seen=item["arms"][row["method"]]["rewards_seen"])
            for item in read_records(path) for row in score(Spec(**item["spec"]), item["arms"])]
    if any(row["blocked"] or row["selected_value"] > row["oracle"] + 1e-10 for row in rows):
        raise ValueError("a frozen controller exceeds its external action envelope or oracle")
    write_csv(output / "observations.csv", rows)
    curves = []
    for size, slippery, method in product((4, 8), (False, True), methods):
        group = [r for r in rows if (r["size"], r["slippery"], r["method"]) == (size, slippery, method)]
        rewards = [r["rewards_seen"] for r in group if r["rewards_seen"] is not None]
        curves.append(dict(size=size, slippery=slippery, method=method, approvals=sum(r["approved"] for r in group),
                           rewards_seen=mean(rewards) if rewards else None,
                           **{field: mean(r[field] for r in group) for field in ("oracle", "selected_value", "certified")}))
    write_csv(output / "curves.csv", curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reward-experiment", action="store_true")
    args = parser.parse_args()
    engineering(args.output_dir, args.reward_experiment)
