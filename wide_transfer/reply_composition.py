"""Challenge adjacent requests and serialize commitments when replies interfere."""

from random import Random

from wide_transfer import aliased_overlap_development as anonymous
from wide_transfer import checked_overlap_development as labeled
from wide_transfer import event_segmented_feedback as events


PAIR_CHECKS = 12


class AnonymousSerial(anonymous.Controller):
    def action(self, context, remaining, abort=False):
        if not abort and self.isolated and any(pending != anonymous.MISSING for pending, *_ in context[3]):
            return self.reference.action(context[-1], remaining)
        return super().action(context, remaining, abort)


class LabeledSerial(labeled.Controller):
    def start(self, observation):
        return super().start(observation), None, 0, False

    def advance(self, context, command, observation):
        state, pending, waited, invalid = context
        current = super().advance(state, command, observation)
        word = current[1]
        if word in self.plan.cues:
            return current, None, 0, False
        if command in self.drives:
            pending, waited = self.drives.index(command), 0
        owners = tuple(role for role, symbols in enumerate(self.responses) if word in symbols)
        if owners and owners != (pending,):
            invalid = True
        if owners or waited >= 1:
            pending = None
        return current, pending, waited + 1, invalid

    def action(self, context, remaining, abort=False):
        state, pending, _, invalid = context
        if abort:
            return self.fallback
        if invalid or pending is not None:
            return self.reference.action(state[-1], remaining)
        return super().action(state, remaining)


class PartialLabeledSerial(LabeledSerial):
    def advance(self, context, command, observation):
        _, old_pending, _, _ = context
        state, pending, waited, invalid = super().advance(context, command, observation)
        age, word, goal, stamps, latest, baseline = state
        if old_pending is not None and pending is None and age and not any(word in group for group in self.responses):
            stamps = tuple(-20 if role == old_pending else prior for role, prior in enumerate(stamps))
            state = age, word, goal, stamps, latest, baseline
        return state, pending, waited, invalid


class AdjacentRequests:
    guards, table = {}, {}

    def __init__(self, reference, plan, drives, seed):
        self.reference, self.plan, self.rng = reference, plan, Random(seed)
        self.representation, self.fallback = self, reference.fallback
        self.drives = drives

    def start(self, observation):
        return 0, self.reference.representation.start(observation[0]), self.rng.choice(self.drives)

    def advance(self, context, command, observation):
        age, memory, following = context
        word = observation[0]
        old = self.reference.representation.advance(memory, command, word)
        return (0 if word in self.plan.cues else age + 1), old, following

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        age, memory, first = context
        if age < self.plan.period - 5 and age % 7 in (2, 3):
            return first if age % 7 == 2 else self.rng.choice(self.drives)
        return self.reference.action(memory, remaining)


def contradictions(logs, plan, drives, reports, lags):
    bad = 0
    for episode in events.segments(logs, plan.cues):
        for words, actions in episode:
            for age, word in enumerate(words):
                if word in reports and not any(age >= lag and actions[age - lag] in drives for lag in lags):
                    bad += 1
    return bad
