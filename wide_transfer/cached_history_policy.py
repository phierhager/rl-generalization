"""Reuse deterministic decisions from an unchanged fitted motion policy."""

from wide_transfer.history_conditioned_control import Policy


CACHE_SIZE = 4096


class CachedHistoryPolicy(Policy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.decisions = {}

    def action(self, context, remaining, abort=False):
        _, states, past = context
        if abort or any(state is None for state in states):
            return super().action(context, remaining, abort)
        # The fitted planner uses the decoded states and command history for this branch.
        key = states, past
        if key in self.decisions:
            return self.decisions[key]
        choice = super().action(context, remaining)
        if len(self.decisions) == CACHE_SIZE:
            self.decisions.clear()
        self.decisions[key] = choice
        return choice
