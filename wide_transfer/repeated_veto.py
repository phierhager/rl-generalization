"""Build and verify a veto for an observed repeated decision."""

from itertools import product

from wide_transfer.history_qualification import HistoryRoleGuard


def signature(guard, context, action):
    candidate = guard.proposal.base.decision(context.proposal)
    if candidate is None or action != candidate[1] or action == guard.reference.action(context.reference, context.remaining):
        return None
    _, token = candidate[0]
    lag = next((i for i, reading in enumerate(reversed(context.proposal.history), 1) if reading == token), 0)
    return context.remaining, lag, context.proposal.last_command == action


def matches(observed, veto):
    if observed is None:
        return False
    remaining, lag, repeated = observed
    last, required_lag, required_repeat = veto
    return remaining <= last and required_lag in (None, lag) and required_repeat in (None, repeated)


class CheckedVeto(HistoryRoleGuard):
    def __init__(self, original, veto):
        super().__init__(original.reference, original.proposal, original.horizon, original.known,
                         original.share_roles, original.role_key)
        self.veto = veto

    def choice(self, context):
        action, checked, withdrawn = super().choice(context)
        if not withdrawn and matches(signature(self, context, action), self.veto):
            return self.reference.action(context.reference, context.remaining), checked, True
        return action, checked, withdrawn


def nominate(observed):
    options = {option for _, _, signatures, harm in observed if harm for remaining, lag, repeated in signatures
               for option in product((remaining,), (None, lag), (None, repeated))}
    ranked = []
    for option in sorted(options, key=repr):
        positive = negative = 0
        for _, _, signatures, harm in observed:
            if any(matches(item, option) for item in signatures):
                positive += harm
                negative += not harm
        if positive >= 3:
            ranked.append((positive / (positive + negative), positive, -negative, option))
    return max(ranked, key=lambda item: item[:-1])[-1] if ranked else None
