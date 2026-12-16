"""Propose learned commitment histories under the existing protected audit."""

from hashlib import sha256
from unittest.mock import patch

from wide_transfer import acquired_readout_roles as readout
from wide_transfer import readout_history_contrasts as history
from wide_transfer import recurrent_randomized_service as service
from wide_transfer import repeated_readout_evidence as repeated
from wide_transfer.persistent_event_feedback import readings


MAX_CUES, MAX_ROLES = 16, 4
BUILD, SHORTLIST, SCREEN = readout.build, service.shortlist, service.screen
VALIDATE = readout.validate_producers


def survey(cues, _recurring, actions, episodes):
    """Cover supported opportunities before trying another command at a cue."""
    reference = {cue: set() for cue in cues}
    for episode in episodes:
        for cue, (_, command, _) in zip(readings(episode), episode.trace, strict=True):
            if cue in reference:
                reference[cue].add(command)
    candidates = {cue: tuple(action for action in actions if reference[cue] != {action}) for cue in cues}
    return [(cue, candidates[cue][index]) for index in range(len(actions))
            for cue in cues if index < len(candidates[cue])]


def control(reference, horizon, rules, *, evidence=False):
    if rules and rules[0][0][0] == history.TAG:
        return history.restore(reference, rules, evidence=evidence)
    return repeated.control(reference, horizon, rules, evidence=evidence)


def validate_producers(sample, reference, roles, passive, seed):
    tokens = {role.cue: frozenset(role.tokens) for role in roles}
    measure = readout.measurements

    def attributed(path, cue, observed):
        return {(lag, token) for lag, token in measure(path, cue, observed) if token in tokens[cue]}

    with patch.object(readout, 'measurements', attributed):
        return VALIDATE(sample, reference, roles, passive, seed)


class Fit:
    def __init__(self, mode, role_limit):
        self.mode, self.role_limit = mode, role_limit
        self.proposal = None
        self.details = dict(history_mode=mode, history_survey_sha256='', history_fit_sha256='',
                            history_visits=0, learned_history_cues=())

    def fit(self, sample, reference, roles, passive, cues, commands, seed, timing):
        if not timing:
            raise ValueError('ordered histories require checked timing of acquired readings')
        records, loss = history.randomized_records(sample, reference, roles, passive, cues, commands, seed)
        visits = sum(len(visits) for _, visits in records)
        if loss or not visits:
            return {}, len(records)+loss, loss, '', 0
        signature = sha256(repr(records).encode()).hexdigest()
        contrast = history.fit(records, commands, self.mode)
        self.proposal = history.encode(contrast, roles, passive) if contrast.decisions else None
        self.details.update(history_fit_sha256=signature, history_visits=visits,
                            learned_history_cues=tuple(sorted(contrast.decisions)))
        placeholders = {(cue,): actions[0] for cue, actions in contrast.decisions.items()}
        return placeholders, len(records), 0, signature, 0

    def checked(self, rules):
        if rules and rules[0][0][0] == readout.TAG and self.proposal is not None:
            return self.proposal
        return rules

    def shortlist(self, world, reader, reference, capability, proposed, baseline, floor, score, seed):
        return SHORTLIST(world, reader, reference, capability, self.checked(proposed), baseline, floor, score, seed)

    def screen(self, world, reader, reference, capability, rules, floor, score, seed):
        return SCREEN(world, reader, reference, capability, self.checked(rules), floor, score, seed)

    def build(self, world, reference, capability, deadline, seed, floor, score, *, timing):
        discovery = repeated.RepeatedEvidence(aggregate=False)
        self.proposal = None
        self.details.update(history_survey_sha256='', history_fit_sha256='', history_visits=0, learned_history_cues=())

        def discover(sample, *args):
            records = []

            def observe(actor):
                trial, raw, safe = sample(actor)
                records.append((raw, safe, readings(trial), tuple(command for _, command, _ in trial.trace)))
                return trial, raw, safe

            with patch.object(readout, 'MAX_ROLES', self.role_limit):
                checked = discovery.discover(observe, *args)
            self.details['history_survey_sha256'] = sha256(repr(records).encode()).hexdigest()
            return checked

        with (patch.multiple(readout, MAX_CUES=MAX_CUES, MAX_ROLES=MAX_ROLES, discover=discover,
                             validate_producers=validate_producers, fit=self.fit, control=control),
              patch.object(repeated, 'survey_commands', survey),
              patch.multiple(service, shortlist=self.shortlist, screen=self.screen)):
            proposals, status, receipt = BUILD(world, reference, capability, deadline, seed, floor, score, timing=timing)
        checked = tuple((gain, history.TAG, self.checked(rules)) for gain, _, rules in proposals)
        return checked, status, dict(receipt, **self.details)


def build(portfolio, world, reference, capability, deadline, seed, floor, score, *, mode, role_limit=MAX_ROLES):
    candidate = Fit(mode, role_limit)
    with patch.object(readout, 'build', candidate.build):
        options, status, receipt = portfolio.compare(world, reference, capability, deadline, seed, floor, score, timed=True)
    return options, status, dict(receipt, **candidate.details)
