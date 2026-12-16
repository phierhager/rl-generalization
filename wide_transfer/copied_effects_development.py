"""Test whether checked observation copies support reward discovery by composition."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.copied_effect_geometry import Geometry, fit_geometry
from wide_transfer.core import episode, select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.learned_readout_memory_development import raw
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import PublicVector, assess, expose_public
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.structural_portfolio_panel import NativeEpisodes as PackingEpisodes
from wide_transfer.temporal_portfolio_panel import NativeEpisodes as TemporalEpisodes
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.typed_portfolio import PortfolioFit


WORLDS = {"flat_pack": PackingEpisodes, "dots_and_boxes": TemporalEpisodes, "cleaner": TemporalEpisodes}
REGIMES = ("stationary", "dynamics", "objective", "observation", "actions")
ARMS = ("ordinary", "one_write", "compose_writes", "factorized_writes")
DRAWS = range(1062900, 1062908)
ENGINEERING = 1062960
SHARDS, BEAM = 4, 48


class PairedProbe(Controller):
    def __init__(self, first, horizon, actions, fallback, rng):
        super().__init__(Representation(), fallback)
        self.first, self.horizon, self.actions, self.rng = first, horizon, actions, rng

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1:
            return self.fallback
        age = self.horizon - remaining
        return self.first[age] if age < len(self.first) else self.rng.choice(self.actions)


def observations(trials, actions):
    groups = []
    for trial in trials:
        if not isinstance(trial.observation, PublicVector):
            continue
        before = raw(trial.observation)
        seen = []
        for _, action, outcome in trial.trace:
            if action not in actions or not isinstance(outcome.observation, PublicVector):
                break
            after = raw(outcome.observation)
            seen.append((before, action, after, outcome.done))
            before = after
        if seen:
            groups.append(seen)
    return groups


def stage(groups):
    resets = np.asarray([group[0][0] for group in groups])
    first = np.asarray([group[0][2] for group in groups])
    commands = np.asarray([group[0][1] for group in groups])
    if len(resets) < 32:
        return None
    fields = np.flatnonzero(np.ptp(resets, axis=0) == 0)
    for field in fields:
        origin = resets[0, field]
        values = first[:, field]
        if len(np.unique(values)) < 4 or np.any(values == origin):
            continue
        distinct = {int(a): np.unique(values[commands == a]) for a in np.unique(commands)}
        levels = [v[0] for v in distinct.values()]
        if any(len(v) != 1 for v in distinct.values()) or len(set(levels)) != len(levels):
            continue
        returns = sum(any(after[field] == origin for _, _, after, _ in group[1:]) for group in groups)
        if returns >= 16:
            return int(field), origin, {v[0]: a for a, v in distinct.items()}
    return None


def macros(groups, phase, neutral, assigned):
    records = defaultdict(list)
    for index, group in enumerate(groups):
        for before, command, after, terminal in group:
            if before[phase] not in assigned or (after[phase] != neutral and not terminal):
                continue
            first = assigned[before[phase]]
            records[first, command].append((index % 3, before, after, terminal))
    return records


def signature(fields):
    return sum(1 << i for i, present in enumerate(fields) if present)


@dataclass(frozen=True)
class Copy:
    sources: tuple[int, ...]

    def predict(self, inputs, full):
        if any(choices & inputs and choices & (full ^ inputs) for choices in self.sources):
            return None
        return signature(choices & inputs for choices in self.sources)


def check_copy(transitions, static, written):
    groups, before, after, terminal = (np.asarray(col) for col in zip(*transitions, strict=True))
    output = after[:, written] > before[:, written]
    positives = output.any(axis=1)
    training = positives & (groups != 2)
    if (positives & (groups == 0)).sum() < 2 or (positives & (groups == 1)).sum() < 2:
        return None, 0
    bits = np.column_stack((before[:, static], np.zeros(len(before)), np.ones(len(before)))) == 1
    possible = np.all(bits[training, None, :] == output[training, :, None], axis=0)
    if not possible.any(axis=1).all():
        return None, 0
    copy = Copy(tuple(signature(row) for row in possible))
    full = (1 << bits.shape[1]) - 1
    verified = 0
    for k in np.flatnonzero(groups == 2):
        prediction = copy.predict(signature(bits[k]), full)
        observed = signature(output[k])
        if prediction is None:
            continue
        if positives[k]:
            if prediction != observed:
                return None, 0
            verified += 1
        elif terminal[k] and prediction and prediction & signature(before[k, written]) == 0:
            return None, 0
    return (copy, verified) if verified >= 2 else (None, 0)


@dataclass(frozen=True)
class Effects:
    phase: int
    neutral: float
    assigned: dict
    static: tuple[int, ...]
    written: tuple[int, ...]
    copies: dict
    verified: int
    geometry: Geometry | None
    geometry_checks: int

    def options(self, inputs):
        packed = signature((*inputs, False, True))
        full = (1 << (len(inputs) + 2)) - 1
        return tuple((pair, mask) for pair, copy in self.copies.items() if (mask := copy.predict(packed, full)))


def fit_effects(groups):
    training = [group for index, group in enumerate(groups) if index % 3 != 2]
    phase = stage(training)
    if phase is None:
        return None
    direction, neutral, assigned = phase
    both = [(before, after) for group in training for before, _, after, _ in group]
    before, after = (np.asarray(col) for col in zip(*both, strict=True))
    binary = (((before == 0) | (before == 1)) & ((after == 0) | (after == 1))).all(axis=0)
    changed = after != before
    resets = np.asarray([group[0][0] for group in training])
    static = tuple(np.flatnonzero(binary & ~changed.any(axis=0) & (np.ptp(resets, axis=0) > 0)))
    written = tuple(np.flatnonzero(binary & ~(before > after).any(axis=0) & ((after > before).sum(axis=0) >= 4)))
    if not (2 <= len(static) <= 128 and 2 <= len(written) <= 128):
        return None
    static_index, written_index = np.asarray(static), np.asarray(written)
    held = [row for index, group in enumerate(groups) if index % 3 == 2 for row in group]
    if not held:
        return None
    first, last = (np.asarray(col) for col in zip(*[(first, last) for first, _, last, _ in held], strict=True))
    if np.any(first[:, static_index] != last[:, static_index]) or np.any(first[:, written_index] > last[:, written_index]):
        return None
    records = macros(groups, direction, neutral, assigned)
    candidates, checked = {}, 0
    for pair, failed_and_successful in sorted(records.items()):
        copy, count = check_copy(failed_and_successful, static_index, written_index)
        if copy is not None:
            candidates[pair] = copy
            checked += count
    geometry, verified = fit_geometry(records, written_index, binary & ~changed.any(axis=0))
    if candidates or geometry is not None:
        return Effects(direction, neutral, assigned, static, written, candidates, checked, geometry, verified)
    return None


def compose(occupied, options, limit, first):
    candidates = [(pair, mask) for pair, mask in options if not occupied & mask]
    entry = [(pair, mask) for pair, mask in candidates if first is None or pair[0] == first]
    if not entry:
        return None
    paths = {occupied | mask: pair for pair, mask in entry}
    best = max(paths, key=int.bit_count)
    selected = paths[best]
    for _ in range(1, limit):
        following = {}
        for state in sorted(paths, key=int.bit_count, reverse=True)[:BEAM]:
            for _, mask in candidates:
                if not state & mask:
                    following.setdefault(state | mask, paths[state])
        if not following:
            break
        trial = max(following, key=int.bit_count)
        if trial.bit_count() > best.bit_count():
            best, selected = trial, following[trial]
        paths = following
    return selected


class EffectPolicy(Controller):
    def __init__(self, effects, fallback, arm):
        super().__init__(Representation(), fallback)
        self.effects, self.arm = effects, arm

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1 or not isinstance(context[0], PublicVector):
            return self.fallback
        values = raw(context[0])
        effects = self.effects
        phase = values[effects.phase]
        first = None if phase == effects.neutral else effects.assigned.get(phase)
        if first is None and phase != effects.neutral:
            return self.fallback
        depth = (remaining - 1 + (first is not None)) // 2
        if depth == 0:
            return self.fallback
        static, writable = values[list(effects.static)], values[list(effects.written)]
        if not np.isin(static, (0, 1)).all() or not np.isin(writable, (0, 1)).all():
            return self.fallback
        options = effects.geometry.options(values) if self.arm == "factorized_writes" else effects.options(tuple(bool(bit) for bit in static))
        pair = compose(signature(writable), options, 1 if self.arm == "one_write" else depth, first)
        if pair is None:
            return self.fallback
        return pair[first is not None]


def case(family, regime, draw):
    make = WORLDS[family]
    seed = f"copied-effects:{family}:{draw}"
    source = expose_public(make(family, regime, 0, f"training:{seed}"))
    ledger = PayoffObserver(source)
    try:
        world = CheckedTrials(source)
        interface = world.interface
        fallback = interface.fallback
        actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {fallback}))
        fit = PortfolioFit(interface, f"learner:{seed}", ledger.floor)
        rng = Random(f"interventions:{seed}")
        options = list(product(actions, repeat=2))
        while world.spent < BUDGET.fit:
            rng.shuffle(options)
            for commands in options:
                if world.spent >= BUDGET.fit:
                    break
                probe = PairedProbe(commands, interface.horizon, actions, fallback, rng)
                trial = episode(world, BUDGET.fit, probe)
                if trial.trace:
                    learn_trial(fit, trial, fallback)
                else:
                    fit.learn(trial)
        bank = build_bank(fit)
        model = fit_effects(observations(fit.trials, actions))
        if source.blocked:
            raise ValueError("the shared probe left the protected catalogue")
    finally:
        source.close()

    ranking = expose_public(make(family, regime, 0, f"screening:{seed}"))
    try:
        selected, _ = select(CheckedTrials(ranking), bank, BUDGET.screen)
    finally:
        ranking.close()
    identity = probe_digest(fit.trials)
    for arm in ARMS:
        offered = model is not None and (model.geometry is not None if arm == "factorized_writes"
                                        else arm != "ordinary" and bool(model.copies))
        policy = DeadlineController(EffectPolicy(model, fallback, arm)) if offered else bank[selected]
        value, _, certified, trials = assess(make, family, regime, seed, policy)
        yield dict(family=family, regime=regime, draw=draw, arm=arm, fit_hash=identity, commands=BUDGET.fit,
                   positive=sum(t.returned > ledger.floor for t in fit.trials), offered=offered,
                   copy_pairs=len(model.copies) if model else 0, copy_checks=model.verified if model else 0,
                   factor_pairs=len(model.geometry.pieces) * len(model.geometry.positions) if model and model.geometry else 0,
                   factor_checks=model.geometry_checks if model else 0,
                   certified=certified, value=value, released=value if certified else ledger.floor,
                   fitting_loss=any(outcome.reward < ledger.floor for outcome in ledger.paid),
                   assessed_loss=any(trial.returned < ledger.floor for trial in trials))


def study(family, shard, output, smoke):
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    regimes = ("stationary",) if smoke else REGIMES
    rows = [row for draw, regime in product(draws, regimes) for row in case(family, regime, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    study(args.family, args.shard, args.output, args.smoke)
