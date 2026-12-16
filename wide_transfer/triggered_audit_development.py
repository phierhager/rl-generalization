"""Audit one policy edit on shared histories where it can change a decision."""

import argparse
from collections import defaultdict, deque
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import Controller, PairedAudit, Representation
from wide_transfer.core import episode, select
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.repair_window_development import FAMILIES, environment
from wide_transfer.structured_fit import StructuredFit


DRAWS = range(887000, 887016)
ARMS = ("whole_rollout", "triggered")


def decision(context, remaining, action, horizon):
    return context, min(3, 4 * (remaining - 1) // horizon), action


class OneEdit:
    def __init__(self, base, horizon, trigger, action):
        self.base, self.horizon, self.trigger, self.replacement = base, horizon, trigger, action
        self.representation, self.fallback = base.representation, base.fallback
        self.guards, self.table = base.guards, base.table
        self.activated = False

    def action(self, context, remaining, abort=False):
        if remaining == self.horizon:
            self.activated = False
        planned = self.base.action(context, remaining, abort)
        if not abort and remaining > 1 and not self.activated:
            if decision(context, remaining, planned, self.horizon) == self.trigger:
                self.activated = True
                return self.replacement
        return planned


def visit(trial, policy, horizon):
    context = policy.representation.start(trial.observation)
    for remaining, action, outcome in trial.trace:
        if remaining > 1:
            yield decision(context, remaining, action, horizon)
        context = policy.representation.advance(context, action, outcome.observation)


def choice(world, incumbent, limit):
    values = defaultdict(list)
    horizon = world.interface.horizon
    while world.spent + horizon + 1 <= limit:
        trial = episode(world, limit, incumbent)
        for key in set(visit(trial, incumbent, horizon)):
            values[key].append(trial.returned)
    eligible = [key for key, observed in values.items() if len(observed) >= 4]
    return max(sorted(eligible), key=lambda key: sum(1 - value for value in values[key]), default=None)


def nominate(world, incumbent, trigger, limit):
    horizon = world.interface.horizon
    options = tuple(action for action in world.interface.protected if action != world.interface.fallback)
    if trigger[-1] == world.interface.fallback:
        options = (*options, world.interface.fallback)
    original = trigger[-1]
    policies = {action: OneEdit(incumbent, horizon, trigger, action) for action in options}
    samples = defaultdict(list)
    while world.spent + len(options) * (horizon + 1) <= limit:
        for action in options:
            policy = policies[action]
            trial = episode(world, limit, policy)
            if policy.activated:
                samples[action].append(trial.returned)
    promising = [action for action in options if action != original and len(samples[action]) >= 2]
    if promising and len(samples[original]) >= 2:
        action = max(promising, key=lambda a: mean(samples[a]))
        if mean(samples[action]) > mean(samples[original]):
            return action
    return None


def paired(world, policies, limit, triggered):
    proof = PairedAudit(1)
    horizon, baseline = world.interface.horizon, world.interface.fixed_retreat
    queues = [deque(), deque()]
    activation = runs = 0
    while world.spent + 2 * (horizon + 1) <= limit:
        for index, policy in enumerate(policies):
            trial = episode(world, limit, policy)
            runs += 1
            activation += policy.activated
            if not triggered or policy.activated:
                queues[index].append((trial.returned - baseline) / (1 - baseline))
        if queues[0] and queues[1]:
            proof.add(queues[1].popleft(), queues[0].popleft())
            if proof.positive_bound() > 0:
                return True, runs, len(proof.differences), activation
    return False, runs, len(proof.differences), activation


def evaluate(family, seed, policy):
    world = environment(family, "stationary", 0, f"evaluation:{seed}")
    try:
        cap = world.interface.horizon + 1
        return mean(episode(world, world.spent + cap, policy).returned for _ in range(32))
    finally:
        world.close()


def case(family, draw):
    seed = f"triggered-audit:{family}:{draw}"
    world = environment(family, "stationary", 0, f"protected:{seed}")
    reference = Controller(Representation(), world.interface.fallback)
    try:
        baseline = episode(world, 2, reference).returned
        fit = StructuredFit(world.interface, seed, baseline)
        fit.advance(world, BUDGET.fit, BUDGET.fit - world.spent)
        bank = {name: DeadlineController(policy) for name, policy in fit.bank().items()}
        selected, _ = select(world, bank, world.spent + BUDGET.screen)
        incumbent = bank[selected]
    finally:
        world.close()
    world = environment(family, "stationary", 0, f"incumbent-audit:{seed}")
    try:
        horizon = world.interface.horizon
        admitted = normalized_audit(world, incumbent, reference, 4096, 1, 0.0)["bound"] > 0
    finally:
        world.close()
    trigger = action = None
    supported = False
    if admitted:
        world = environment(family, "stationary", 0, f"screen:{seed}")
        try:
            trigger = choice(world, incumbent, BUDGET.screen)
            action = nominate(world, incumbent, trigger, world.spent + BUDGET.screen) if trigger is not None else None
        finally:
            world.close()
        if action is not None:
            intended = (*trigger[:2], action)
            supported = any(intended in visit(trial, incumbent, horizon) for trial in fit.trials)
    base = evaluate(family, seed, incumbent) if admitted else baseline
    changed = evaluate(family, seed, OneEdit(incumbent, horizon, trigger, action)) if action is not None else base
    for arm in ARMS:
        accepted, runs, pairs, activation = False, 0, 0, 0
        if action is not None:
            world = environment(family, "stationary", 0, f"edit-audit:{seed}")
            try:
                policies = (OneEdit(incumbent, horizon, trigger, trigger[-1]), OneEdit(incumbent, horizon, trigger, action))
                accepted, runs, pairs, activation = paired(world, policies, 4096, arm == "triggered")
            finally:
                world.close()
        yield dict(family=family, draw=draw, arm=arm, admitted=admitted, proposed=action is not None,
                   unsupported=action is not None and not supported, accepted=accepted, runs=runs, pairs=pairs,
                   activated=activation, base=base, edited=changed, released=changed if accepted else base)


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::2] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        summary.append(dict(family=family, arm=arm, draws=len(group),
                            **{field: sum(row[field] for row in group) for field in ("admitted", "proposed", "unsupported", "accepted")},
                            **{field: mean(row[field] for row in group) for field in ("runs", "pairs", "activated", "base", "edited", "released")}))
    write_csv(output / "triggered-audit.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)
