"""Transport checked completion rules through partly hidden public readings."""

from collections import defaultdict
from functools import cache

from online_study.learning import Controller
from wide_transfer.learned_readout_memory_development import raw
from wide_transfer.public_readout_development import PublicVector


def normalize(weights):
    total = sum(weights.values())
    return tuple((state, chance / total) for state, chance in sorted(weights.items())) if total else ()


class CompletionBelief:
    def __init__(self, model, actions, starts):
        self.model = model
        self.start_distribution = normalize(starts)
        self.commands = {action: index for index, action in enumerate(actions)}
        self.fields = (*model.atoms, *(a for _, a, _ in model.groups), *(b for _, _, b in model.groups))
        self.atoms, self.groups = len(model.atoms), len(model.groups)

    def observed(self, observation):
        if not isinstance(observation, PublicVector):
            return 0, 0
        values = raw(observation)
        visible, bits = 0, 0
        for index, field in enumerate(self.fields):
            if values[field] in (0, 1):
                visible |= 1 << index
                bits |= int(values[field]) << index
        return visible, bits

    def pack(self, state):
        board, first, other = state
        return board | first << self.atoms | other << (self.atoms + self.groups)

    def probability(self, prior, command, readout, done, won=False):
        visible, bits = readout
        matching = defaultdict(float)
        if command is None:
            for state, weight in prior:
                if self.pack(state) & visible == bits:
                    matching[state] += weight
        else:
            for before, weight in prior:
                for state, ended, probability in self.model.successors(before, command):
                    if ended != done or self.pack(state) & visible != bits:
                        continue
                    successful = ended and state[0] == self.model.filled and self.model.success(*state[1:])
                    if ended and successful != won:
                        continue
                    matching[state] += weight * probability
        return sum(matching.values()), normalize(matching)

    def start(self, observation):
        reading = self.observed(observation)
        _, belief = self.probability(self.start_distribution, None, reading, False)
        return belief, reading[0]

    def advance(self, context, action, observation):
        reading = self.observed(observation)
        if action not in self.commands:
            return (), reading[0]
        _, belief = self.probability(context[0], self.commands[action], reading, False)
        return belief, reading[0]

    @cache
    def forecast(self, belief, visible, command):
        pay, future = 0., defaultdict(lambda: defaultdict(float))
        for state, likelihood in belief:
            for after, done, chance in self.model.successors(state, command):
                weight = likelihood * chance
                if not done:
                    future[self.pack(after) & visible][after] += weight
                elif after[0] == self.model.filled and self.model.success(*after[1:]):
                    pay += weight
        groups = tuple((sum(outcomes.values()), normalize(outcomes)) for outcomes in future.values())
        return pay, groups

    @cache
    def best(self, belief, visible, remaining):
        if not belief or remaining <= 0:
            return 0., None
        choices = []
        for command in range(self.atoms):
            pay, next_groups = self.forecast(belief, visible, command)
            future = sum(mass * self.best(posterior, visible, remaining - 1)[0] for mass, posterior in next_groups)
            choices.append((pay + future, command))
        return max(choices)

    def immediate(self, belief):
        if not belief:
            return 0., None
        return max((sum(chance * (1 + self.model.effects(state, 1 << command)[1].bit_count())
                        for state, chance in belief if not state[0] & (1 << command)), command)
                   for command in range(self.atoms))


class CompletionBeliefPolicy(Controller):
    def __init__(self, belief, actions, fallback, planning):
        super().__init__(belief, fallback)
        self.actions = actions
        self.planning = planning

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1:
            return self.fallback
        belief, visible = context
        score, selected = (self.representation.best(belief, visible, remaining - 1) if self.planning
                           else self.representation.immediate(belief))
        return self.actions[selected] if score > 0 else self.fallback
