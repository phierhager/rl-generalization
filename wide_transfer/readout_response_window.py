"""Attribute at most one reply to each protected query within a checked window."""

from dataclasses import replace
from unittest.mock import patch

from wide_transfer import compact_readout_development as compact
from wide_transfer import live_readout_decision_development as live
from wide_transfer import readout_decision_selection as selection
from wide_transfer import readout_timing_repair as timing


EXACT, WINDOW = 'exact_reply_timing', 'checked_reply_window'
ARMS = EXACT, WINDOW
BASE_ROLES = selection.pooled_roles
BASE_RUN, BASE_CONTROL = live.run, live.control


def window_roles(episodes, passive, commands, minimum_effect):
    # Discovery estimates the effect of an action over this entire window.
    # The compact fit still runs its independent producer omission checks.
    roles = BASE_ROLES(episodes, passive, commands, minimum_effect)
    return tuple(replace(role, delays=timing.LAGS) for role in roles)


class SingleReply(compact.RequestReadout):
    def __init__(self, reference, roles, *args, **kwargs):
        super().__init__(reference, roles, *args, **kwargs)
        self.report_tokens = frozenset(token for role in roles for token in role.tokens).difference(self.passive)

    def start(self, observation):
        return super().start(observation), False

    def advance(self, state, action, observation):
        previous, invalid = state
        if previous[0][1] in self.cues:
            invalid = False
        base, histories, markers, active = super().advance(previous, action, observation)
        reference, cue, values, ages = base
        if cue in self.report_tokens:
            owners = [index for index, (age, role) in enumerate(zip(ages, self.roles, strict=True))
                      if age in role.delays and cue in role.tokens]
            if len(owners) == 1:
                index, = owners
                ages = (*ages[:index], None, *ages[index+1:])
            else:
                invalid = True
        return ((reference, cue, values, ages), histories, markers, active), invalid

    def action(self, state, remaining, abort=False):
        context, invalid = state
        reference, cue, _, _ = context[0]
        if not abort and invalid and cue in self.cues:
            return self.reference.action(reference, remaining)
        return super().action(context, remaining, abort)


def control(reference, horizon, rules, *, evidence=False):
    with patch.object(compact, 'RequestReadout', SingleReply):
        return BASE_CONTROL(reference, horizon, rules, evidence=evidence)


def run(world, reference, seed, floor, score, arm, **kwargs):
    roles = window_roles if arm == WINDOW else BASE_ROLES
    with (patch.object(selection, 'pooled_roles', roles),
          patch.object(compact, 'RequestReadout', SingleReply),
          patch.object(live, 'ARCHIVE', timing.Repair)):
        return BASE_RUN(world, reference, seed, floor, score, live.ARMS[1], **kwargs)
