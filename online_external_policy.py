"""Compare pessimistic planning and protected screening on shared external data."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import file_hash, write_csv, write_json
from online_event import execute
from online_external_frontier import Explorer
from online_external_lake import LakeEpisodes, Spec, audit, evaluate, score
from online_study.__main__ import compressed_records, read_records
from online_study.experiment import Interaction, UNINFORMATIVE, identifier
from online_study.learning import Controller, PLANNING_DISCOUNT, PlanningModel


ENGINEERING_SEEDS = range(461000, 461016)


def learn(spec, seed, budget):
    environment = LakeEpisodes(spec, f"probe:{seed}")
    try:
        learner = Interaction(environment, seed, UNINFORMATIVE, "uniform", lambda _: None)
        learner.episode(2, "reference", learner.reference)
        explorer = Explorer(learner.active_actions, seed, reward_guided=True)
        while environment.spent < budget:
            anchor = observation = environment.reset()
            trace = []
            for remaining in range(spec.horizon, 0, -1):
                if environment.spent == budget:
                    break
                action = explorer.action(observation)
                executed, outcome = environment.step(action)
                trace.append((remaining, executed, outcome))
                explorer.learn(observation, executed, outcome._replace(done=outcome.done and remaining > 1))
                observation = outcome.observation
                if outcome.done:
                    break
            environment.truncate()
            learner.learner.learn(anchor, trace)
        return learner, environment.spent, environment.blocked
    finally:
        environment.close()


def plan(model, pseudo_failures):
    """Shrink the return of scarce transition rows toward a zero-return outcome."""
    support = model.counts / (model.counts + pseudo_failures)
    continuation = np.zeros(len(model.contexts))
    decisions = []
    for _ in range(model.interface.horizon):
        values = support * model.values(PLANNING_DISCOUNT * continuation)
        values[:, model.fallback] = model.ref
        choices = values.argmax(axis=1)
        continuation = values.max(axis=1)
        choices[continuation <= model.ref] = model.fallback
        decisions.append(choices)
    table = {context: tuple(model.actions[index] for index in row)
             for context, row in zip(model.contexts, np.asarray(decisions).T, strict=True)}
    return Controller(model.rep, model.interface.fallback, table)


def screen(candidates, spec, seed, budget):
    environment = LakeEpisodes(spec, seed)
    scores = defaultdict(list)
    selected = next(iter(candidates))
    try:
        while environment.spent + spec.horizon + 1 <= budget:
            name = min(candidates, key=lambda proposed: len(scores[proposed]))
            observation = environment.reset()
            reward = execute(candidates[name], observation, spec.horizon, lambda action, _: environment.step(action)[1])
            scores[name].append(reward)
        tried = [name for name in candidates if scores[name]]
        if tried:
            selected = max(tried, key=lambda name: mean(scores[name]))
        return dict(selected=selected, returns=dict(scores), spent=environment.spent, blocked=environment.blocked)
    finally:
        environment.close()


def freeze(spec):
    root = f"external-policy:{spec.size}:{spec.seed}"
    learner, steps, blocked = learn(spec, root, 2048)
    nominal, predicted = learner.propose()
    compact = PlanningModel(learner.learner.models[0], learner.learner)
    candidates = {"nominal": nominal, "light": plan(compact, 0.25), "moderate": plan(compact, 1.0),
                  "strong": plan(compact, 2.0)}
    selection = screen(candidates, spec, f"screen:{root}", 768)
    arms = {}
    for method, name, selection_steps in (("nominal", "nominal", 0), ("screened", selection["selected"], selection["spent"])):
        candidate = candidates[name]
        data = candidate.record()
        confirmed = audit(candidate, spec, f"confirm:{root}", 4096 - steps - selection_steps)
        arms[method] = dict(data=data, sha=identifier(data), forecast=predicted["gain"] if name == "nominal" else None,
                            fit_steps=steps, screen_steps=selection_steps, audit=confirmed, selected=name,
                            blocked=blocked + (selection["blocked"] if method == "screened" else 0) + confirmed["blocked"])
    return dict(arms=arms, bank={name: plan.record() for name, plan in candidates.items()}, screen=selection)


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
        arms = item["arms"]
        spec = Spec(**item["spec"])
        best = max(evaluate(spec, Controller.restore(data, spec.horizon))[0] for data in item["bank"].values())
        for row in score(spec, arms):
            arm = arms[row["method"]]
            if row["fit_steps"] + arm["screen_steps"] + row["audit_steps"] > 4096 or row["blocked"]:
                raise ValueError("a frozen controller exceeds its interaction budget or action envelope")
            rows.append(dict(row, selected=arm["selected"], screen_steps=arm["screen_steps"], best=best))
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
