"""Test pooling decisions whose observed action consequences are compatible."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_study.experiment import UNINFORMATIVE
from online_study.learning import Controller, LearningState, PlanningModel, Predictor, Representation
from wide_transfer.core import episode, select
from wide_transfer.develop import aligned_plan
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.envelope_panel import EnvelopeEpisodes
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.transport_panel import TransportEpisodes
from wide_transfer.typed_portfolio import PortfolioFit


FAMILIES = ("doorkey", "taxi")
ARMS = ("typed", "strict_partition", "shared_responses")
DRAWS = range(850000, 850016)


def action_rows(trials, fallback):
    rows = defaultdict(Counter)
    states = set()
    for trial in trials:
        state = trial.observation
        states.add(state)
        for remaining, action, result in trial.trace:
            if action != fallback:
                rows[state, action][result.observation, result.done and remaining > 1, result.reward] += 1
                states.add(result.observation)
            state = result.observation
    return states, rows


def quotient(states, rows, relaxed):
    labels = dict.fromkeys(states, 0)
    for _ in range(6):
        measured = defaultdict(dict)
        for (state, action), outputs in rows.items():
            n = sum(outputs.values())
            if n < 2:
                continue
            masses = Counter()
            for (successor, terminal, reward), observations in outputs.items():
                key = (terminal, round(4 * reward), 0 if terminal else labels[successor])
                masses[key] += observations
            common = max(masses, key=lambda key: (masses[key], key))
            if 2 * masses[common] >= n:
                measured[state][action] = common

        assignment = {}
        order = sorted(states, key=lambda state: (-len(measured[state]), state))
        if not relaxed:
            classes = {}
            for state in order:
                tag = tuple(sorted(measured[state].items()))
                assignment[state] = classes.setdefault(tag, len(classes))
        else:
            classes = []
            for state in order:
                evidence = measured[state]
                best, overlap = None, 0
                for index, known in enumerate(classes):
                    shared = evidence.keys() & known.keys()
                    if len(shared) > overlap and all(evidence[action] == known[action] for action in shared):
                        best, overlap = index, len(shared)
                if best is None:
                    best = len(classes)
                    classes.append({})
                classes[best].update(evidence)
                assignment[state] = best
        if labels == assignment:
            break
        labels = assignment
    return labels


class Partition:
    kind, last_action, memory = 0, False, ()

    def __init__(self, labels):
        self.labels = labels

    def start(self, observation):
        return (self.labels.get(observation, -1),)

    def advance(self, context, action, observation):
        return self.start(observation)


def propose(trials, interface, baseline, labels):
    model = LearningState(interface, UNINFORMATIVE)
    predictor = Predictor(Partition(labels))
    model.models = [predictor]
    model.fallback_returns.append(baseline)
    for trial in trials:
        model.learn(trial.observation, trial.trace)
    policy = aligned_plan(PlanningModel(predictor, model), 0.25)
    policy.guards = {}
    return DeadlineController(policy)


def environment(family, seed):
    constructor = TransportEpisodes if family == "taxi" else EnvelopeEpisodes
    return constructor(family, "stationary", 0, seed)


def case(family, draw):
    seed = f"response-partition:{family}:{draw}"
    train = environment(family, f"training:{seed}")
    reference = Controller(Representation(), train.interface.fallback)
    try:
        baseline = episode(train, 2, reference).returned
        fit = PortfolioFit(train.interface, seed, baseline)
        fit.advance(train, BUDGET.fit, effort=BUDGET.fit - train.spent)
        typed = {name: DeadlineController(policy) for name, policy in fit.bank().items()}
        states, rows = action_rows(fit.trials, train.interface.fallback)
        partitions = {arm: quotient(states, rows, arm == "shared_responses") for arm in ARMS[1:]}
        policies = {arm: propose(fit.trials, train.interface, baseline, labels) for arm, labels in partitions.items()}
    finally:
        train.close()

    for arm in ARMS:
        world = environment(family, f"checking:{seed}")
        try:
            bank = typed if arm == "typed" else {arm: policies[arm]}
            selected, _ = select(world, bank, BUDGET.screen)
            policy = bank[selected]
            proof = normalized_audit(world, policy, reference, BUDGET.initial - BUDGET.fit, 1, 0.0)
        finally:
            world.close()
        world = environment(family, f"validation:{seed}")
        try:
            n, unsupported, values = 0, 0, []
            horizon = world.interface.horizon
            for _ in range(32):
                trial = episode(world, world.spent + horizon + 1, policy)
                values.append(trial.returned)
                state = trial.observation
                for _, action, result in trial.trace:
                    if action != world.interface.fallback:
                        n += 1
                        unsupported += (state, action) not in rows
                    state = result.observation
        finally:
            world.close()
        approved = proof["reason"] == "gain"
        value = mean(values)
        yield dict(family=family, draw=draw, arm=arm, states=len(states), approved=approved, value=value,
                   classes=len(set(partitions[arm].values())) if arm in partitions else len(states),
                   unsupported=unsupported / n if n else 0.0, gain=(value - baseline) / (1 - baseline) if approved else 0.0)


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::2] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        means = {field: mean(row[field] for row in group) for field in ("states", "classes", "value", "unsupported", "gain")}
        summary.append(dict(family=family, arm=arm, draws=len(group), approved=sum(row["approved"] for row in group), **means))
    write_csv(output / "response-partition.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
