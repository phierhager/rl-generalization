"""Test a shared latent action mixture against independently audited proposals."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import file_hash, write_csv, write_json
from online_external_lake import Spec, audit, evaluate, score
from online_external_policy import learn, plan, screen
from online_study.__main__ import compressed_records, read_records
from online_study.experiment import identifier
from online_study.learning import Controller, PLANNING_DISCOUNT, PlanningModel, Representation


ENGINEERING_SEEDS = range(551000, 551012)


def action_evidence(learner, actions):
    rows = defaultdict(dict)
    for (context, action), counts in learner.models[0].rows.items():
        if action in actions:
            rows[context[0]][action] = counts
    tables = {}
    for state, seen in rows.items():
        outcomes = sorted({outcome for counts in seen.values() for outcome in counts})
        n = len(outcomes)
        counts = np.asarray([[seen.get(action, {}).get(outcome, 0) for outcome in outcomes] for action in actions])
        if n**len(actions) > 16000:
            continue
        assignments = np.asarray(list(product(range(n), repeat=len(actions))))
        emissions = assignments[:, :, None] == np.arange(n)
        tables[state] = outcomes, counts, emissions
    return tables


def fit_mixture(evidence, initial):
    matrix = initial.copy()
    assignments = {}
    likelihood = 0.0
    for epoch in range(7):
        updated = np.full_like(matrix, 0.5)
        likelihood = 0.0
        for state, (outcomes, counts, emissions) in evidence.items():
            predictions = np.einsum("ab,nby->nay", matrix, emissions)
            stabilized = 0.98 * predictions + 0.02 / len(outcomes)
            losses = (counts * np.log(stabilized)).sum(axis=(1, 2))
            best = int(losses.argmax())
            chosen = emissions[best]
            likelihood += float(losses[best])
            assignments[state] = outcomes, counts.sum(axis=1), predictions[best]
            if epoch < 6:
                weights = counts / stabilized[best]
                updated += 0.98 * matrix * (weights @ chosen.T)
        if epoch < 6:
            matrix = updated / updated.sum(axis=1, keepdims=True)
    return assignments, likelihood


def mixture_policy(learner, prediction, actions):
    states = sorted({*prediction, *learner.starts, *(o[0] for outcomes, _, _ in prediction.values() for o in outcomes)})
    indices = {state: i for i, state in enumerate(states)}
    width = np.zeros((len(states), len(actions)))
    sources, destinations, probabilities, rewards = [], [], [], []
    for state, (outcomes, counts, probabilities_by_action) in prediction.items():
        for a, probability in enumerate(probabilities_by_action):
            i = indices[state]
            width[i, a] = counts[a] / (counts[a] + 0.5)
            for weight, (observation, reward, _, done) in zip(probability, outcomes, strict=True):
                sources.append(i * len(actions) + a)
                destinations.append(len(states) if done else indices[observation])
                probabilities.append(weight)
                rewards.append(reward)
    sources = np.asarray(sources, dtype=np.intp)
    destinations = np.asarray(destinations, dtype=np.intp)
    probabilities = np.asarray(probabilities)
    rewards = np.asarray(rewards)
    continuation = np.zeros(len(states) + 1)
    decisions = []
    tokens = (*actions, learner.interface.fallback)
    for _ in range(learner.interface.horizon):
        projected = probabilities * np.minimum(1.0, rewards + PLANNING_DISCOUNT * continuation[destinations])
        estimated = np.bincount(sources, weights=projected, minlength=width.size).reshape(width.shape)
        values = width * estimated
        best = values.max(axis=1)
        choices = values.argmax(axis=1)
        choices[best <= learner.reference] = len(actions)
        decisions.append(choices)
        continuation[:-1] = np.maximum(learner.reference, best)
    table = {(state,): tuple(tokens[index] for index in row)
             for state, row in zip(states, np.asarray(decisions).T, strict=True)}
    return Controller(Representation(), learner.interface.fallback, table)


def freeze(spec):
    root = f"external-mixture:{spec.size}:{spec.seed}"
    run, spent, blocked = learn(spec, root, 2048)
    learner = run.learner
    actions = tuple(run.active_actions)
    nominal, predicted = run.propose()
    compact = PlanningModel(learner.models[0], learner)
    bank = {"nominal": nominal, "light": plan(compact, 0.25), "moderate": plan(compact, 1.0),
            "strong": plan(compact, 2.0)}
    evidence = action_evidence(learner, actions)
    uniform = np.full((len(actions), len(actions)), 1.0 / len(actions))
    diagonal = np.eye(len(actions))
    starts = (0.65 * diagonal + 0.35 * uniform,
              (1 - 0.98 * diagonal) / (len(actions) - 0.98))
    fitted, likelihood = max((fit_mixture(evidence, start) for start in starts), key=lambda result: result[1])
    augmented = dict(mixture=mixture_policy(learner, fitted, actions), **bank) if fitted else bank
    arms = {}
    for method, candidates in (("direct", bank), ("mixture", augmented)):
        screened = screen(candidates, spec, f"screen:{root}", 768)
        selected = screened["selected"]
        policy = candidates[selected]
        data = policy.record()
        confirm = audit(policy, spec, f"confirmation:{root}", 4096 - spent - screened["spent"])
        arms[method] = dict(data=data, sha=identifier(data), fit_steps=spent, screen_steps=screened["spent"],
                            blocked=confirm["blocked"] + screened["blocked"] + blocked, audit=confirm,
                            selected=selected, forecast=predicted["gain"] if selected == "nominal" else None)
    return dict(arms=arms, bank={name: plan.record() for name, plan in augmented.items()}, likelihood=likelihood)


def engineering(output):
    output.mkdir(parents=True, exist_ok=True)
    settings = list(product((4, 8), ENGINEERING_SEEDS))
    path = output / "frozen.jsonl.gz"
    with compressed_records(path) as write:
        for size, seed in settings:
            spec = Spec(size, True, seed, generated=False)
            write(dict(spec=asdict(spec), **freeze(spec)))
    write_json(output / "freeze.json", dict(cases=len(settings), hashes={path.name: file_hash(path)}))
    rows = []
    for item in read_records(path):
        spec = Spec(**item["spec"])
        arms = item["arms"]
        ceiling = {name: evaluate(spec, Controller.restore(data, spec.horizon))[0] for name, data in item["bank"].items()}
        for row in score(spec, arms):
            arm = arms[row["method"]]
            if row["fit_steps"] + arm["screen_steps"] + row["audit_steps"] > 4096 or row["blocked"]:
                raise ValueError("a frozen controller exceeds its interaction budget or action envelope")
            subset = [value for name, value in ceiling.items() if name != "mixture" or row["method"] == "mixture"]
            rows.append(dict(row, selected=arm["selected"], screen_steps=arm["screen_steps"], best=max(subset)))
    write_csv(output / "observations.csv", rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["size"], row["method"]].append(row)
    curves = [dict(size=size, method=method, approvals=sum(r["approved"] for r in group),
                   **{field: mean(r[field] for r in group) for field in ("oracle", "best", "selected_value", "certified")})
              for (size, method), group in groups.items()]
    write_csv(output / "curves.csv", curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    engineering(parser.parse_args().output_dir)
