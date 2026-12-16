"""Identify a stochastic accumulation and commitment model from public transitions."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
from math import log, sqrt
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.completion_portfolio_panel import NativeEpisodes
from wide_transfer.core import select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.learned_readout_memory_development import raw
from wide_transfer.panel import REGIMES
from wide_transfer.public_readout_development import PublicVector, assess, collect, expose_public
from wide_transfer.structured_decisions import build_bank
from wide_transfer.structural_portfolio_panel import NativeEpisodes as StructuralEpisodes
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials


WORLDS = {"open_spiel_pig": NativeEpisodes, "liars_dice": StructuralEpisodes}
ARMS = ("ordinary", "pooled_counter", "conditional_counter")
DRAWS = range(1063400, 1063408)
ENGINEERING, SHARDS = 1063460, 4


@dataclass(frozen=True)
class Transition:
    group: int
    before: np.ndarray
    after: np.ndarray
    action: int
    terminal: bool
    gain: bool
    remaining: int


def observations(trials, actions, floor):
    output = []
    for index, trial in enumerate(trials):
        before = trial.observation
        for remaining, action, outcome in trial.trace:
            after = outcome.observation
            if action in actions and isinstance(before, PublicVector) and isinstance(after, PublicVector):
                output.append(Transition(index % 3, raw(before), raw(after), action, outcome.done,
                                         outcome.reward > floor, remaining))
            before = after
    return output


@dataclass(frozen=True)
class Structure:
    banked: int
    opponent: int | None
    pending: int
    bank: int
    roll: int

    def state(self, readout):
        return int(readout[self.banked]), int(readout[self.opponent]) if self.opponent is not None else 0, int(readout[self.pending])


def structure(rows, actions, masked=False):
    first, last = (np.asarray(part) for part in zip(*[(row.before, row.after) for row in rows], strict=True))
    if first.shape[1] > 12:
        return None
    changes = last - first
    integral = ((first >= 0) & (last >= 0) & (first % 1 == 0) & (last % 1 == 0)).all(axis=0)
    fresh = (changes < 0).any(axis=0) & ((changes >= 0) | (last == 0)).all(axis=0)
    growing = (changes > 0).sum(axis=0) >= 8
    banks = np.flatnonzero(integral & growing & (changes >= 0).all(axis=0))
    if masked and (len(banks) != 1 or not ((first < 0).all(axis=0) & (np.ptp(first, axis=0) == 0)).any()):
        return None
    choices = ((banks[0], None),) if masked else permutations(banks, 2)
    cmds = np.asarray([row.action for row in rows])
    matches = []
    for (own, other), pending, (save, roll) in product(choices, np.flatnonzero(integral & fresh),
                                                     permutations(actions, 2)):
        saved = cmds == save
        pres = first[:, pending]
        if ((saved & (pres > 0)).sum() >= 8 and (changes[saved, own] == pres[saved]).all()
                and (changes[~saved, own] == 0).all() and (last[saved, pending] == 0).all()):
            matches.append(Structure(int(own), int(other) if other is not None else None, int(pending), save, roll))
    return matches[0] if len(matches) == 1 else None


def outcomes(model, rows):
    for row in rows:
        yield row, model.state(row.before), model.state(row.after)


def bounds(model, rows):
    below, reached = [], []
    for row, (own, other, _), (saved, rival, _) in outcomes(model, rows):
        below.extend((own, other))
        if not row.terminal:
            below.extend((saved, rival))
        elif row.remaining > 2 and max(saved - own, rival - other) > 0:
            reached.append(max(saved, rival))
    if not reached or min(reached) != max(below) + 1:
        return None
    threshold = min(reached)
    wins = [rival for row, _, (saved, rival, _) in outcomes(model, rows) if saved >= threshold and row.gain]
    losses = [rival for row, _, (saved, rival, _) in outcomes(model, rows) if saved >= threshold and not row.gain]
    if not wins or (losses and max(wins) >= min(losses)):
        return None
    return threshold, max(wins)


def effect(model, threshold, row, before, after):
    own, other, pending = before
    saved, rival, carry = after
    if min((*before, *after)) < 0 or rival < other:
        return None
    if row.action == model.bank:
        if saved != own + pending or carry != 0:
            return None
        return ("win", 0) if saved >= threshold else ("bank", rival - other)
    if saved != own:
        return None
    if own + pending >= threshold:
        return ("invalid", 0) if row.terminal and after == before else None
    if carry == 0:
        return "reset", rival - other
    if carry > pending and rival == other:
        return "increment", carry - pending
    return None


def normalized(masses):
    total = sum(masses.values())
    return tuple((key, value / total) for key, value in sorted(masses.items()))


@dataclass(frozen=True)
class CounterFit:
    structure: Structure
    target: int
    max_opponent: int
    increments: tuple
    transitions: tuple
    supported: int


def fit_counter(rows, actions, conditional):
    if len(actions) != 2 or len(rows) < 64:
        return None
    fitting = [row for row in rows if row.group != 2]
    model = structure(fitting, actions)
    result = bounds(model, fitting) if model is not None else None
    if result is None:
        return None
    threshold, opponent_limit = result
    rolls, pooled, visits = Counter(), Counter(), defaultdict(Counter)
    for row, before, after in outcomes(model, fitting):
        response = effect(model, threshold, row, before, after)
        if response is None:
            return None
        mode, delta = response
        if mode in ("bank", "reset"):
            pooled[delta] += 1
            visits[before[1]][delta] += 1
        if mode in ("reset", "increment"):
            rolls[delta if mode == "increment" else 0] += 1
    if 0 not in rolls or len(rolls) < 3 or len(pooled) < 2:
        return None

    checked = 0
    for row, before, after in outcomes(model, (row for row in rows if row.group == 2)):
        response = effect(model, threshold, row, before, after)
        if response is None:
            return None
        mode, delta = response
        if (mode == "increment" and delta not in rolls) or (mode in ("bank", "reset") and delta not in pooled):
            return None
        if row.gain and mode == "win":
            if after[1] > opponent_limit:
                return None
            checked += 1
        if row.gain != (mode == "win" and after[1] <= opponent_limit):
            return None
    if checked < 3:
        return None
    global_probabilities = normalized(pooled)
    transitions = tuple(normalized({delta: visits[other][delta] + 24 * prob for delta, prob in global_probabilities})
                        if conditional else global_probabilities for other in range(threshold))
    return CounterFit(model, threshold, opponent_limit, normalized(rolls), transitions, checked)


class CounterPolicy(Controller):
    def __init__(self, fitted, fallback):
        super().__init__(Representation(), fallback)
        self.fitted = fitted
        self.value = lru_cache(maxsize=400000)(self.evaluate)

    def evaluate(self, own, other, pending, remaining):
        learned = self.fitted
        if remaining <= 0 or other > learned.max_opponent:
            return 0., self.fallback
        if own + pending >= learned.target:
            return 1., learned.structure.bank

        def pass_turn(saved):
            return sum(probability * self.value(saved, other + increment, 0, remaining - 1)[0]
                       for increment, probability in learned.transitions[other])

        hold = pass_turn(own + pending)
        roll = sum(probability * (self.value(own, other, pending + increment, remaining - 1)[0]
                                  if increment else pass_turn(own)) for increment, probability in learned.increments)
        return max((hold, learned.structure.bank), (roll, learned.structure.roll))

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1 or not isinstance(context[0], PublicVector):
            return self.fallback
        state = self.fitted.structure.state(raw(context[0]))
        return self.value(*state, remaining - 1)[1] if min(state) >= 0 else self.fallback


def exposure(model, rows, threshold):
    rolls, passes, deaths = Counter(), Counter(), Counter()
    previous = charge = wins = 0
    for row, before, after in outcomes(model, rows):
        if row.remaining >= previous:
            charge = 0
        previous = row.remaining
        response = effect(model, threshold, row, before, after)
        if response is None:
            return None
        mode, delta = response
        if row.gain != (mode == "win"):
            return None
        wins += row.gain
        if mode in ("reset", "increment"):
            rolls[delta if mode == "increment" else 0] += 1
        if mode in ("bank", "reset") and row.remaining > 2:
            passes[charge] += 1
            deaths[charge] += row.terminal
            charge += 1
    return rolls, passes, deaths, wins


@dataclass(frozen=True)
class HiddenCounterFit:
    structure: Structure
    target: int
    increments: tuple
    survival: tuple
    supported: int
    max_opponent: None = None


def fit_hidden_counter(rows, actions, conditional):
    if len(actions) != 2 or len(rows) < 64:
        return None
    fitting = [row for row in rows if row.group != 2]
    model = structure(fitting, actions, masked=True)
    if model is None:
        return None
    wins = [model.state(row.after)[0] for row in fitting if row.gain]
    nonterminal = [model.state(row.after)[0] for row in fitting if not row.terminal]
    if not wins or not nonterminal or min(wins) != max(nonterminal) + 1:
        return None
    target = min(wins)
    trained, held = (exposure(model, group, target) for group in (fitting, [row for row in rows if row.group == 2]))
    if trained is None or held is None or held[-1] < 3:
        return None
    rolls, passes, deaths, _ = trained
    checked_rolls, checked_passes, checked_deaths, checked_wins = held
    if 0 not in rolls or len(rolls) < 3 or not checked_rolls.keys() <= rolls.keys() or not passes:
        return None
    penalty = log(4 * max(1, len(passes)) / .05) / 2
    for turn in passes.keys() & checked_passes.keys():
        rate = deaths[turn] / passes[turn]
        measured = checked_deaths[turn] / checked_passes[turn]
        radius = sqrt(penalty / passes[turn]) + sqrt(penalty / checked_passes[turn])
        if abs(rate - measured) > radius:
            return None
    pooled = sum(deaths.values()) / sum(passes.values())
    survival = tuple(1 - (deaths[turn] + 24 * pooled) / (passes[turn] + 24) if conditional else 1 - pooled
                     for turn in range(max(passes) + 1))
    return HiddenCounterFit(model, target, normalized(rolls), survival, checked_wins)


class TurnHistory:
    def __init__(self, structure):
        self.structure = structure

    def start(self, observation):
        return observation, 0

    def advance(self, context, action, observation):
        passed = False
        if isinstance(observation, PublicVector):
            _, _, pending = self.structure.state(raw(observation))
            passed = action == self.structure.bank or (action == self.structure.roll and pending == 0)
        return observation, context[1] + int(passed)


class HiddenCounterPolicy(CounterPolicy):
    def __init__(self, fitted, fallback):
        super().__init__(fitted, fallback)
        self.representation = TurnHistory(fitted.structure)

    def evaluate(self, own, turns, pending, remaining):
        learned = self.fitted
        if remaining <= 0:
            return 0., self.fallback
        if own + pending >= learned.target:
            return 1., learned.structure.bank
        rate = learned.survival[turns] if turns < len(learned.survival) else 0.

        def pass_turn(saved):
            return rate * self.value(saved, turns + 1, 0, remaining - 1)[0]

        hold = pass_turn(own + pending)
        roll = sum(probability * (self.value(own, turns, pending + increment, remaining - 1)[0]
                                  if increment else pass_turn(own)) for increment, probability in learned.increments)
        return max((hold, learned.structure.bank), (roll, learned.structure.roll))

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1 or not isinstance(context[0], PublicVector):
            return self.fallback
        own, _, pending = self.fitted.structure.state(raw(context[0]))
        return self.value(own, context[1], pending, remaining - 1)[1] if min(own, pending) >= 0 else self.fallback


def case(family, regime, draw):
    make = WORLDS[family]
    seed = f"counter-structure:{family}:{draw}"
    fit, interface, spent = collect(make, family, regime, seed)
    actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback}))
    rows = observations(fit.trials, actions, interface.fixed_retreat)
    bank = build_bank(fit)
    screening = expose_public(make(family, regime, 0, f"screening:{seed}"))
    try:
        selected, _ = select(CheckedTrials(screening), bank, BUDGET.screen)
        if screening.blocked:
            raise ValueError("the candidate screen left the protected action catalogue")
    finally:
        screening.close()
    identity = probe_digest(fit.trials)
    for arm in ARMS:
        learned = None
        factory = CounterPolicy
        if arm != "ordinary":
            learned = fit_counter(rows, actions, arm == "conditional_counter")
            if learned is None:
                learned = fit_hidden_counter(rows, actions, arm == "conditional_counter")
                factory = HiddenCounterPolicy
        policy = DeadlineController(factory(learned, interface.fallback)) if learned is not None else bank[selected]
        value, _, certified, trials = assess(make, family, regime, seed, policy)
        yield dict(family=family, regime=regime, draw=draw, arm=arm, shared_hash=identity, spent=spent,
                   target=learned.target if learned is not None else None,
                   goal_limit=learned.max_opponent if learned is not None else None, offered=learned is not None,
                   latent=isinstance(learned, HiddenCounterFit),
                   checked=learned.supported if learned is not None else 0, certified=certified, value=value,
                   released=value if certified else interface.fixed_retreat,
                   assessed_loss=any(trial.returned < interface.fixed_retreat for trial in trials))


def study(family, shard, output, smoke):
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    modes = ("stationary", "objective", "observation") if smoke else REGIMES
    rows = [row for draw, regime in product(draws, modes) for row in case(family, regime, draw)]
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
