"""Use source-local memory when a checked recurring cue separates requests."""

from unittest.mock import patch

from wide_transfer import acquired_readout_roles as readout
from wide_transfer import contextual_readout_proposals as contextual
from wide_transfer import readout_history_proposals as discovery
from wide_transfer import repeated_readout_evidence as repeated


REPEATED_FIT = repeated.RepeatedEvidence
CONTROL = contextual.control


class Fit(contextual.Fit):
    def build(self, *args, **kwargs):
        self.details.update(renewed_scope=(), renewed_fit=False)
        return super().build(*args, **kwargs)

    def fit(self, sample, reference, roles, passive, cues, commands, seed, timing):
        scope = repeated.separator(self.survey.paths, roles)
        if scope is None:
            return super().fit(sample, reference, roles, passive, cues, commands, seed, timing)
        model = REPEATED_FIT(aggregate=True)
        model.paths = self.survey.paths
        result = model.fit(sample, reference, roles, passive, cues, commands, seed, timing)
        choices, resets, losses, digest, _ = result
        self.details.update(renewed_scope=scope, renewed_fit=bool(model.scope), history_fit_sha256=digest,
                            history_visits=model.details['repeated_decisions'], history_selected_mode='renewed_majority')
        if model.scope and choices:
            codes = tuple((role.cue, role.command, role.delays, role.tokens) for role in roles)
            self.proposal = (((repeated.TAG, model.scope, codes, tuple(sorted(passive))), ()),
                             *((key, (command,)) for key, command in sorted(choices.items())))
        return result


def build(portfolio, world, reference, capability, deadline, seed, floor, score):
    candidate = Fit('selected', discovery.MAX_ROLES)
    with patch.object(readout, 'build', candidate.build):
        options, status, receipt = portfolio.compare(world, reference, capability, deadline, seed, floor, score, timed=True)
    return options, status, dict(receipt, **candidate.details)
