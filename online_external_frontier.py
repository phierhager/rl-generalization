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


class Explorer:
    def __init__(self, actions, seed):
        self.actions = tuple(actions)
        self.rng = Random(seed)
        self.states = set()
        self.rows = defaultdict(Counter)
        self.counts = Counter()
        self.observations = 0
        self.planned = -8
        self.policy = {}

    def learn(self, state, action, result):
        self.states.update((state, result.observation))
        self.rows[state, action][result.observation, result.done] += 1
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
        sources, destinations, probabilities = [], [], []
        for (state, action), column in self.rows.items():
            for (successor, done), count in column.items():
                sources.append(indices[state] * n_actions + actions[action])
                destinations.append(len(states) if done else indices[successor])
                probabilities.append(count / self.counts[state, action])
        sources = np.asarray(sources, dtype=np.intp)
        destinations = np.asarray(destinations, dtype=np.intp)
        probabilities = np.asarray(probabilities)
        continuation = np.zeros(len(states) + 1)
        for _ in range(32):
            successors = probabilities * continuation[destinations]
            predicted = np.bincount(sources, weights=successors, minlength=counts.size).reshape(counts.shape)
            utility = local + 0.95 * (1 - local) * predicted
            continuation[:-1] = utility.max(axis=1)
        self.policy = {state: self.actions[index] for state, index in zip(states, utility.argmax(axis=1), strict=True)}
        self.planned = self.observations


def learn_frontier(spec, seed, budget):
    environment = LakeEpisodes(spec, f"probe:{seed}")
    try:
        learner = Interaction(environment, seed, UNINFORMATIVE, "uniform", lambda _: None)
        learner.episode(2, "reference", learner.reference)
        explorer = Explorer(learner.active_actions, seed)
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
        return policy, forecast, environment.spent, environment.blocked
    finally:
        environment.close()


def freeze(spec, fit_budget=2048, budget=4096):
    root = f"external-frontier:{spec.size}:{spec.seed}"
    arms = {}
    for method in METHODS:
        if method == "frontier":
            policy, forecast, steps, blocked = learn_frontier(spec, root, fit_budget)
        else:
            policy, forecast, steps, blocked = learn(spec, root, method, fit_budget)
        data = policy.record()
        confirmation = audit(policy, spec, f"confirmation:{root}", budget - steps)
        arms[method] = dict(data=data, sha=identifier(data), forecast=forecast["gain"],
                            fit_steps=steps, blocked=blocked + confirmation["blocked"], audit=confirmation)
    return arms


def engineering(output):
    output.mkdir(parents=True, exist_ok=True)
    settings = list(product((4, 8), (False, True), ENGINEERING_SEEDS))
    path = output / "frozen.jsonl.gz"
    with compressed_records(path) as write:
        for size, slippery, seed in settings:
            spec = Spec(size, slippery, seed, generated=False)
            write(dict(spec=asdict(spec), arms=freeze(spec)))
    write_json(output / "freeze.json", dict(cases=len(settings), hashes={path.name: file_hash(path)}))
    rows = [row for item in read_records(path) for row in score(Spec(**item["spec"]), item["arms"])]
    if any(row["blocked"] or row["selected_value"] > row["oracle"] + 1e-10 for row in rows):
        raise ValueError("a frozen controller exceeds its external action envelope or oracle")
    write_csv(output / "observations.csv", rows)
    curves = []
    for size, slippery, method in product((4, 8), (False, True), METHODS):
        group = [r for r in rows if (r["size"], r["slippery"], r["method"]) == (size, slippery, method)]
        curves.append(dict(size=size, slippery=slippery, method=method, approvals=sum(r["approved"] for r in group),
                           **{field: mean(r[field] for r in group) for field in ("oracle", "selected_value", "certified")}))
    write_csv(output / "curves.csv", curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    engineering(parser.parse_args().output_dir)
