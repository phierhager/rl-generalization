"""Use protected response probes to repair action IDs in a frozen controller."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import linear_sum_assignment

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer import typed_study
from wide_transfer.core import episode
from wide_transfer.deployment_timing import verified_cases
from wide_transfer.evidence_budget import audit
from wide_transfer.gain_sign_design import hellinger
from wide_transfer.study import optional_mean
from wide_transfer.typed_panel import FAMILIES, TypedEpisodes, exact_value, oracle
from wide_transfer.typed_portfolio import restore


FAMILY_NAMES = ("pendulum", "goofspiel")
MODES = ("actions", "objective", "observation", "dynamics")
DRAWS = range(typed_study.DRAW_BASE, typed_study.DRAW_BASE + 16)
TRIALS = 64
BUDGET = 4096


class RenamedRepresentation:
    def __init__(self, base, inverse):
        self.base, self.inverse = base, inverse

    def start(self, observation):
        return self.base.start(observation)

    def advance(self, context, action, observation):
        return self.base.advance(context, self.inverse.get(action, action), observation)


class RemappedPolicy:
    def __init__(self, base, mapping):
        self.base, self.mapping = base, mapping
        self.fallback = base.fallback
        self.table = base.table
        self.representation = RenamedRepresentation(base.representation, {new: old for old, new in mapping.items()})
        self.guards = {(ctx, mapping.get(action, action)): signature for (ctx, action), signature in base.guards.items()}

    def action(self, context, remaining, abort=False):
        action = self.base.action(context, remaining, abort)
        return self.mapping.get(action, action)

    def contradiction(self, context, action, outcome):
        expected = self.guards.get((context, action))
        return expected is not None and expected != (outcome.observation, outcome.reward, outcome.cost)


def action_support(record):
    if "feedback" in record:
        return set(record["feedback"][1:])
    actions = {action for _, changes in record["rows"] for _, action in changes}
    if "compact" in record:
        actions.update(action_support(record["compact"]))
    actions.discard(record["fallback"])
    return actions


class ResponseProbe:
    def __init__(self, environment, actions):
        self.environment = environment
        self.signatures = {action: Counter() for action in actions}
        self.features = environment.interface.features // 2

    def add(self, trials):
        for action, counts in self.signatures.items():
            for _ in range(trials):
                initial = self.environment.reset()
                _, result = self.environment.step(action)
                self.environment.truncate()
                if self.features:
                    for index in range(self.features):
                        view = int(bool(initial & (1 << index)))
                        direction = int(bool(result.observation & (1 << (self.features + index))))
                        counts[index, view, direction] += 1
                else:
                    counts[initial, result.observation] += 1

    def profiles(self):
        values = {}
        for action, counts in self.signatures.items():
            if not self.features:
                total = sum(counts.values())
                values[action] = {key: count / total for key, count in counts.items()}
            else:
                profiles = []
                for index in range(self.features):
                    for view in (0, 1):
                        up, down = counts[index, view, 1], counts[index, view, 0]
                        profiles.append((up + 0.5) / (up + down + 1))
                values[action] = tuple(profiles)
        return values


def probe(family, regime, seed, actions):
    environment = TypedEpisodes(family, regime, 0, seed)
    try:
        experiment = ResponseProbe(environment, actions)
        experiment.add(TRIALS)
        return experiment.profiles(), environment.spent
    finally:
        environment.close()


def distance(left, right):
    if isinstance(left, dict):
        return hellinger(left, right)
    return mean((a - b) ** 2 for a, b in zip(left, right, strict=True))


def match(before, after):
    old, new = tuple(before), tuple(after)
    costs = [[distance(before[a], after[b]) for b in new] for a in old]
    rows, cols = linear_sum_assignment(costs)
    return {old[i]: new[j] for i, j in zip(rows, cols, strict=True)}


def audit_value(family, regime, seed, candidate, allowance, attempt=1):
    world = TypedEpisodes(family, regime, 0, f"repair-audit:{seed}")
    try:
        reference = Controller(Representation(), world.interface.fallback)
        proof = audit(world, candidate, reference, allowance, 64, attempt)
        return proof["bound"] > 0, world.spent
    finally:
        world.close()


def evaluator(family, regime, seed, candidate):
    if FAMILIES[family].exact:
        return exact_value(candidate, family, regime)
    world = TypedEpisodes(family, regime, 0, f"repair-value:{seed}")
    try:
        horizon = world.interface.horizon
        return mean(episode(world, world.spent + horizon + 1, candidate).returned for _ in range(32))
    finally:
        world.close()


def case(family, regime, draw, record):
    seed = f"action-remap:{family}:{draw}"
    horizon = FAMILIES[family].horizon
    champion = restore(record, horizon)
    old = sorted(action_support(record))
    env = TypedEpisodes(family, regime, 0, seed)
    actions = tuple(action for action in env.interface.protected if action != env.interface.fallback)
    env.close()
    before, _ = probe(family, "stationary", f"old-fit:{seed}", old)
    before_valid, _ = probe(family, "stationary", f"old-check:{seed}", old)
    current, fit_cost = probe(family, regime, f"new-fit:{seed}", actions)
    current_valid, validation_cost = probe(family, regime, f"new-check:{seed}", actions)
    mapping = match(before, current)
    retained_distance = mean(distance(before[a], before_valid[a]) for a in old)
    mapped_distance = mean(distance(before[a], current_valid[mapping[a]]) for a in old)
    identity_distance = mean(distance(before[a], current_valid[a]) for a in old)
    mapping_valid = (mapped_distance <= max(0.0025, 2 * retained_distance)
                     and mapped_distance < identity_distance * 0.90)
    used = fit_cost + validation_cost
    reference = FAMILIES[family].baseline
    upper, _ = oracle(family, regime)
    repaired = RemappedPolicy(champion, mapping) if mapping_valid else champion
    for arm, candidate, cost in (("retain", champion, 0), ("remap", repaired, used)):
        approved, audit_cost = audit_value(family, regime, seed, candidate, BUDGET - cost)
        value = evaluator(family, regime, seed, candidate)
        yield dict(draw=draw, family=family, regime=regime, arm=arm, changed=arm == "remap" and mapping_valid,
                   estimate=value, gain=(value - reference) / (upper - reference) if approved else 0,
                   approved=approved, harmful=approved and value < reference - 1e-12,
                   protected_interactions=cost + audit_cost,
                   old_distance=retained_distance, identity_distance=identity_distance, mapped_distance=mapped_distance)


def report(family, directory, output):
    rows = []
    for item in verified_cases(typed_study, directory, (family,)):
        if item["regime"] != "stationary" or item["draw"] not in DRAWS or item["learner"]["initial"] is None:
            continue
        saved = item["learner"]
        record = saved["records"][saved["initial"]]
        if not action_support(record):
            continue
        for regime in MODES:
            rows.extend(case(family, regime, item["draw"], record))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for regime in MODES:
        for arm in ("retain", "remap"):
            group = [row for row in rows if row["regime"] == regime and row["arm"] == arm]
            summary.append(dict(family=family, regime=regime, arm=arm, draws=len(group),
                                remapped=sum(row["changed"] for row in group),
                                approved=sum(row["approved"] for row in group),
                                harmful=sum(row["harmful"] for row in group),
                                gain=optional_mean([row["gain"] for row in group]),
                                interactions=optional_mean([row["protected_interactions"] for row in group])))
    write_csv(output / "remap.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILY_NAMES, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.family, args.input, args.output)
