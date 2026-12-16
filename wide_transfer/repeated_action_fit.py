"""Augment the proposal bank with tested persistent action controls."""

from collections import defaultdict
from random import Random
from statistics import mean

from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.improvement_learner import learn_trial
from wide_transfer.structured_fit import StructuredFit
from wide_transfer.typed_portfolio import Feedback


class RepeatedActionFit(StructuredFit):
    def __init__(self, interface, seed, baseline):
        super().__init__(interface, seed, baseline)
        self.sequence = [action for action in interface.protected if action != interface.fallback]
        Random(f"repetition:{seed}").shuffle(self.sequence)
        self.repeated = defaultdict(list)

    def advance(self, world, limit, effort):
        start = world.spent
        if not self.trials and self.sequence:
            cap = world.interface.horizon + 1
            probe_budget = min(4096, 2 * len(self.sequence) * cap, (limit - start) // 2, effort)
            for action in self.sequence * 2:
                if world.spent + cap > start + probe_budget:
                    break
                policy = DeadlineController(Feedback(0, action, action, world.interface.fallback))
                trial = episode(world, start + probe_budget, policy)
                self.repeated[action].append(trial.returned)
                learn_trial(self, trial, world.interface.fallback)
        super().advance(world, limit, max(0, effort - (world.spent - start)))

    def bank(self):
        bank = super().bank()
        productive = [a for a, observations in self.repeated.items() if max(observations) > self.state.reference]
        if productive:
            action = max(productive, key=lambda a: mean(self.repeated[a]))
            del bank["history" if "history" in bank else "context"]
            bank["repeated_action"] = Feedback(0, action, action, self.state.interface.fallback)
        return bank


def repeated(record):
    if not record:
        return False
    if "feedback" in record:
        _, low, high = record["feedback"]
        return low == high
    return repeated(record.get("deadline") or record.get("transport"))


