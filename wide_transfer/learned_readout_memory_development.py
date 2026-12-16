"""Learn persistent observation updates from protected, unlabelled transitions."""

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.public_readout_development import expose_public
from wide_transfer import relative_feedback_native_panel as relative
from wide_transfer import temporal_portfolio_panel as temporal
from wide_transfer.transport_learner import CheckedTrials


DESIGNS = {"cleaner": temporal, "dots_and_boxes": temporal, "sudoku": relative, "quadruple_tank": temporal}
ARMS = ("last_seen", "current_event", "persistent_event")
PATHS = ("random", "witness")
DRAWS = range(1060100, 1060108)
SHARDS = 4
ENGINEERING = 1060160
FIT = 8192
MASK_FIT = 2048
ASSESSMENTS = 24
MINIMUM_WRITES = 3


@dataclass(frozen=True)
class Field:
    index: int
    missing: frozenset
    reset: float
    transition: tuple | None = None
    guards: tuple = ()

    def predict(self, readout, event, previous, arm):
        value = float(readout[self.index])
        if value not in self.missing:
            return value
        previous = self.reset if arm == "current_event" else previous
        if arm != "last_seen" and self.transition and previous == self.transition[0]:
            for guard in self.guards:
                if all(event[coord] == expected for coord, expected in guard):
                    return self.transition[1]
        return previous


def raw(observation):
    return observation.public[:len(observation.public) // 2]


def native(family, regime, seed):
    return expose_public(DESIGNS[family].NativeEpisodes(family, regime, 0, seed))


def probes(family, regime, seed, budget):
    environment = native(family, regime, seed)
    world = CheckedTrials(environment)
    rng = Random(f"commands:{seed}")
    fallback = world.interface.fallback
    actions = tuple(action for action in world.interface.protected if action != fallback)
    starts, traces = [], []
    try:
        while world.spent + 2 <= budget:
            first = raw(world.reset())
            before = first
            fold = len(starts) % 2
            starts.append(first)
            for _ in range(world.interface.horizon - 1):
                if world.spent + 1 >= budget:
                    break
                command = rng.choice(actions)
                _, outcome = world.step(command)
                following = raw(outcome.observation)
                traces.append((command, before, following, fold))
                before = following
                if outcome.done:
                    break
            if environment.start is not None:
                world.step(fallback)
        if environment.blocked or world.spent > budget:
            raise ValueError("readout fitting exceeded the protected interaction budget")
    finally:
        environment.close()
    command, before, after, fold = zip(*traces, strict=True)
    return np.asarray(starts), np.asarray(before), np.asarray(after), np.asarray(command), np.asarray(fold), world.spent


def alphabet(values):
    choices = np.unique(values)
    return set(choices) if 0 < len(choices) <= 16 and np.equal(choices, np.round(choices)).all() else set()


def bits(row):
    return int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little")


def learn_guards(event, before, after, fold, previous, target):
    selected = before == previous
    writes = after == target
    positive, check_positive = (bits(selected & writes & (fold == label)) for label in (0, 1))
    if positive.bit_count() < MINIMUM_WRITES:
        return ()
    negative, check_negative = (bits(selected & ~writes & (fold == label)) for label in (0, 1))
    literals = {}
    for coord in range(event.shape[1]):
        for value in alphabet(event[fold == 0, coord]):
            present = bits(event[:, coord] == value)
            if (present & positive).bit_count() >= MINIMUM_WRITES:
                literals[coord, float(value)] = present
    candidates = {(key,): mask for key, mask in literals.items() if not mask & negative}
    for left, right in combinations(sorted(literals), 2):
        if left[0] != right[0]:
            common = literals[left] & literals[right]
            if not common & negative and (common & positive).bit_count() >= MINIMUM_WRITES:
                candidates[left, right] = common
    result = []
    remaining = positive
    while remaining and candidates and len(result) < 4:
        best = min(candidates, key=lambda key: (-(candidates[key] & remaining).bit_count(), len(key), key))
        predicted = candidates.pop(best)
        explained = predicted & remaining
        if not explained:
            break
        result.append((best, predicted))
        remaining ^= explained
    return tuple(rule for rule, predicted in result if not predicted & check_negative
                 and (predicted & check_positive).bit_count() >= MINIMUM_WRITES)


def learn(prior, current):
    starts, before, after, command, fold, _ = prior
    later = np.concatenate(current[:3])
    earlier = np.concatenate(prior[:3])
    stable, possibilities = [], {}
    for index in range(earlier.shape[1]):
        source = alphabet(earlier[:, index])
        if not source:
            continue
        revised = set(np.unique(later[:, index]))
        censored = frozenset(revised - source)
        hidden = frozenset(source - revised)
        if censored and hidden:
            possibilities[index] = censored, hidden
        elif revised <= source:
            stable.append(index)
    event = np.column_stack((after[:, stable], command))
    fields = []
    for index, (censored, hidden) in possibilities.items():
        resets = Counter(value for value in starts[:, index] if value in hidden)
        if not resets:
            continue
        initial = float(max(resets, key=lambda value: (resets[value], -value)))
        before_values, after_values = before[:, index], after[:, index]
        eligible = np.isin(before_values, tuple(hidden)) & np.isin(after_values, tuple(hidden))
        changes = eligible & (before_values != after_values)
        writes = sorted(set(zip(before_values[changes], after_values[changes], strict=True)))
        transition = None
        guards = ()
        if len(writes) == 1:
            transition, = writes
            guards = learn_guards(event[eligible], before_values[eligible], after_values[eligible], fold[eligible], *transition)
        fields.append(Field(index, censored, initial, transition, guards))
    return tuple(fields), stable


def assessment(family, seed, path, fields, stable):
    reference = native(family, "stationary", seed)
    masked = native(family, "observation", seed)
    left, right = CheckedTrials(reference), CheckedTrials(masked)
    actions = tuple(action for action in left.interface.protected if action != left.interface.fallback)
    commands = Random(f"matched-evaluation:{seed}")
    counters = {arm: Counter() for arm in ARMS}
    targets = {field.index: field for field in fields}
    try:
        for _ in range(ASSESSMENTS):
            actual, observed = raw(left.reset()), raw(right.reset())
            predictions = {arm: {field.index: field.reset for field in fields} for arm in ARMS}
            witness = DESIGNS[family].WITNESSES[family](reference.task, "stationary") if path == "witness" else None
            last_command = -1
            for _ in range(left.interface.horizon - 1):
                changed = np.flatnonzero(actual != observed)
                event = (*observed[stable], last_command)
                scored = {index for index in changed if index in targets and observed[index] in targets[index].missing}
                valid = sum(actual[index] != targets[index].reset for index in scored)
                for arm, estimates in predictions.items():
                    for field in fields:
                        estimates[field.index] = field.predict(observed, event, estimates[field.index], arm)
                    totals = counters[arm]
                    totals["concealed"] += len(changed)
                    totals["scored"] += len(scored)
                    totals["changed"] += valid
                    totals["correct"] += sum(estimates[index] == actual[index] for index in scored)
                    totals["correct_changed"] += sum(estimates[index] == actual[index] != targets[index].reset for index in scored)
                action = witness.action() if witness is not None else commands.choice(actions)
                _, full_result = left.step(action)
                _, masked_result = right.step(action)
                if (full_result.done, full_result.reward) != (masked_result.done, masked_result.reward):
                    raise ValueError("the observation comparison changed the underlying outcome law")
                if full_result.done:
                    break
                actual, observed = raw(full_result.observation), raw(masked_result.observation)
                last_command = action
            if reference.start is not None:
                left.step(left.interface.fallback)
                right.step(right.interface.fallback)
        if reference.blocked or masked.blocked or left.spent != right.spent:
            raise ValueError("masked assessments exceeded the matched protected interface")
        return counters
    finally:
        reference.close()
        masked.close()


def case(family, draw):
    seed = f"learned-readout-memory:{family}:{draw}"
    prior = probes(family, "stationary", f"prior:{seed}", FIT)
    current = probes(family, "observation", f"calibration:{seed}", MASK_FIT)
    fields, stable = learn(prior, current)
    for path in PATHS:
        result = assessment(family, f"assessment:{seed}:{path}", path, fields, stable)
        for arm, values in result.items():
            yield dict(family=family, draw=draw, path=path, arm=arm, fields=len(fields),
                       guards=sum(len(field.guards) for field in fields), fit=prior[-1], calibration=current[-1],
                       **{name: values[name] for name in ("concealed", "scored", "changed", "correct", "correct_changed")})


def study(family, shard, output, smoke):
    DESIGNS[family].lock()
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for draw in draws for row in case(family, draw)]
    pooled = []
    for path, arm in product(PATHS, ARMS):
        group = [r for r in rows if (r["path"], r["arm"]) == (path, arm)]
        totals = {name: sum(r[name] for r in group) for name in ("concealed", "scored", "changed", "correct", "correct_changed")}
        pooled.append(dict(family=family, path=path, arm=arm, draws=len(group), fields=mean(r["fields"] for r in group),
                           guards=mean(r["guards"] for r in group), **totals))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "learned-readout-memory.csv", pooled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=DESIGNS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))
