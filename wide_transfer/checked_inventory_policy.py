"""Compose robust terminal stock plans from checked inventory directions."""

from dataclasses import dataclass
from functools import lru_cache

from wide_transfer.checked_inventory_readout import Reading


@dataclass(frozen=True)
class Path:
    reading: Reading | None = None
    previous: Reading | None = None
    command: int | None = None
    contradicted: bool = False


class InventoryPlans:
    def __init__(self, effects, reference, vocabulary=None, *, familiar=None):
        self.effects, self.reference, self.vocabulary = effects, reference, vocabulary
        self.familiar = familiar
        self.layout = effects.layout
        self.empty = (0,)*self.layout.axes

    @lru_cache(maxsize=24_576)
    def forecast(self, profile, phase, stock, budget):
        if phase == self.layout.phases:
            return {stock: (0, self.reference)}
        outcomes = {}
        word = self.layout.encode(Reading(profile, phase, stock, budget))
        for command in (self.reference, *self.effects.commands):
            if self.vocabulary is not None and command != self.reference and word not in self.vocabulary:
                continue
            states = self.effects.next_states(profile, phase, command, stock, budget, self.reference)
            if not states:
                continue
            paths = [self.forecast(profile, phase+1, *successor) for successor in sorted(states)]
            reached = set.intersection(*(set(path) for path in paths))
            novel = (self.familiar is not None and (word, command) not in self.familiar
                     and all(next_stock != stock for next_stock, _ in states))
            for target in sorted(reached):
                guaranteed = int(novel) + min(path[target][0] for path in paths)
                if target not in outcomes or outcomes[target][0] < guaranteed:
                    outcomes[target] = guaranteed, command
        return outcomes

    def choices(self, profile, phase, stock, budget):
        return {target: plan[1] for target, plan in self.forecast(profile, phase, stock, budget).items()}

    def starts(self, profiles):
        return {profile: self.choices(profile, 0, self.empty, self.layout.budget) for profile in sorted(profiles)}


class InventoryPolicy:
    table, guards = {}, {}

    def __init__(self, plans, targets, fallback):
        self.plans, self.targets, self.fallback = plans, targets, fallback
        self.representation = self

    def start(self, observation):
        word = observation[0]
        reading = self.plans.layout.decode(word)
        invalid = reading is None and word != self.plans.layout.idle
        return Path(reading=reading, contradicted=invalid or not self.valid_start(reading))

    def valid_start(self, reading):
        return (reading is None
                or reading.phase == 0 and reading.stock == self.plans.empty and reading.budget == self.plans.layout.budget)

    def advance(self, state, sent, observation):
        word = observation[0]
        reading = self.plans.layout.decode(word)
        previous = state.reading if state.reading is not None else state.previous
        command = sent if state.reading is not None else state.command
        bad = state.contradicted or (reading is None and word != self.plans.layout.idle)
        if reading is not None and not reading.phase and not self.valid_start(reading):
            bad = True
        if reading is not None and reading.phase:
            if previous is None or reading.context != previous.context or reading.phase != previous.phase+1:
                bad = True
            else:
                possible = self.plans.effects.next_states(previous.context, previous.phase, command,
                                                          previous.stock, previous.budget, self.plans.reference)
                bad = bad or bool(possible) and (reading.stock, reading.budget) not in possible
        return Path(reading, previous, command, bad)

    def action(self, state, _remaining, abort=False):
        if abort:
            return self.fallback
        reading = state.reading
        if state.contradicted or reading is None:
            return self.plans.reference
        goal = self.targets.get(reading.context)
        choices = self.plans.choices(reading.context, reading.phase, reading.stock, reading.budget)
        return choices.get(goal, self.plans.reference)

    def contradiction(self, state, sent, outcome):
        return not outcome.done and self.advance(state, sent, outcome.observation).contradicted
