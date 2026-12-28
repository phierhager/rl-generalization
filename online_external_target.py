"""Reach distant observed states before probing their under-sampled actions."""

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import file_hash, write_csv, write_json
from online_external_frontier import Explorer, learn_frontier
from online_external_lake import LakeEpisodes, Spec, audit, score
from online_study.__main__ import compressed_records, read_records
from online_study.experiment import Interaction, UNINFORMATIVE, identifier


ENGINEERING_SEEDS = range(471000, 471016)


def distances(explorer, start):
    edges = defaultdict(set)
    for (state, _), row in explorer.rows.items():
        edges[state].update(to for to, done, _ in row if not done)
    lengths = {start: 0}
    pending = deque([start])
    while pending:
        origin = pending.popleft()
        for state in sorted(edges[origin]):
            if state not in lengths:
                lengths[state] = lengths[origin] + 1
                pending.append(state)
    return lengths


def reach(explorer, target):
    states = sorted(explorer.states)
    index = {state: i for i, state in enumerate(states)}
    actions = {action: i for i, action in enumerate(explorer.actions)}
    shape = len(states), len(actions)
    sources, destinations, probabilities = [], [], []
    for (state, action), column in explorer.rows.items():
        for (next_state, done, _), count in column.items():
            if done:
                continue
            sources.append(index[state] * len(actions) + actions[action])
            destinations.append(index[next_state])
            probabilities.append(count / explorer.counts[state, action])
    sources = np.asarray(sources, dtype=np.intp)
    destinations = np.asarray(destinations, dtype=np.intp)
    probabilities = np.asarray(probabilities)
    values = np.zeros(len(states))
    values[index[target]] = 1.0
    for _ in range(64):
        forecast = np.bincount(sources, weights=0.98 * probabilities * values[destinations],
                               minlength=shape[0] * shape[1]).reshape(shape)
        values = forecast.max(axis=1)
        values[index[target]] = 1.0
    return {state: explorer.actions[best] for state, best, value in zip(states, forecast.argmax(axis=1), values, strict=True)
            if value > 1e-12}


def learn_target(spec, seed, budget):
    environment = LakeEpisodes(spec, f"probe:{seed}")
    try:
        learner = Interaction(environment, seed, UNINFORMATIVE, "uniform", lambda _: None)
        learner.episode(2, "reference", learner.reference)
        explorer = Explorer(learner.active_actions, seed, reward_guided=True)
        targets = Counter()
        successes = 0
        while environment.spent < budget:
            anchor = observation = environment.reset()
            trace = []
            chosen = anchor
            path = {}
            if successes == 0:
                lengths = distances(explorer, anchor)

                def priority(state):
                    count = min(explorer.counts[state, a] for a in explorer.actions)
                    return (1 + lengths[state]) / ((1 + count) * (1 + targets[state]))

                chosen = max(lengths, key=priority)
                targets[chosen] += 1
                if chosen != anchor:
                    path = reach(explorer, chosen)
            for remaining in range(spec.horizon, 0, -1):
                if environment.spent == budget:
                    break
                if observation == chosen:
                    path = {}
                action = path.get(observation)
                if action is None:
                    action = explorer.action(observation)
                executed, outcome = environment.step(action)
                trace.append((remaining, executed, outcome))
                successes += outcome.reward > 0
                explorer.learn(observation, executed, outcome._replace(done=outcome.done and remaining > 1))
                observation = outcome.observation
                if outcome.done:
                    break
            environment.truncate()
            learner.learner.learn(anchor, trace)
        policy, forecast = learner.propose()
        return policy, forecast, environment.spent, environment.blocked, successes
    finally:
        environment.close()


def freeze(spec):
    seed = f"external-target:{spec.size}:{spec.seed}"
    arms = {}
    for method in ("reward_guided", "target"):
        if method == "target":
            policy, forecast, steps, blocked, successes = learn_target(spec, seed, 2048)
        else:
            policy, forecast, steps, blocked, successes = learn_frontier(spec, seed, 2048, reward_guided=True)
        record = policy.record()
        confirmation = audit(policy, spec, f"confirmation:{seed}", 4096 - steps)
        arms[method] = dict(data=record, sha=identifier(record), forecast=forecast["gain"], fit_steps=steps,
                            blocked=blocked + confirmation["blocked"], audit=confirmation, successes=successes)
    return arms


def engineering(output):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "frozen.jsonl.gz"
    with compressed_records(path) as write:
        for seed in ENGINEERING_SEEDS:
            spec = Spec(8, True, seed, generated=False)
            write(dict(spec=asdict(spec), arms=freeze(spec)))
    write_json(output / "freeze.json", dict(cases=len(ENGINEERING_SEEDS), hashes={path.name: file_hash(path)}))
    rows = [dict(row, successes=item["arms"][row["method"]]["successes"])
            for item in read_records(path) for row in score(Spec(**item["spec"]), item["arms"])]
    if any(row["blocked"] or row["selected_value"] > row["oracle"] + 1e-10 for row in rows):
        raise ValueError("a frozen controller exceeds its external action envelope or oracle")
    write_csv(output / "observations.csv", rows)
    curves = []
    for method in ("reward_guided", "target"):
        group = [r for r in rows if r["method"] == method]
        curves.append(dict(method=method, approvals=sum(r["approved"] for r in group),
                           **{name: mean(r[name] for r in group) for name in ("oracle", "selected_value", "certified", "successes")}))
    write_csv(output / "curves.csv", curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    engineering(parser.parse_args().output_dir)
