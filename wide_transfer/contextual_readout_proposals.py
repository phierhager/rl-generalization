"""Compare pooled readings and learned recodings under the same protected audit."""

from hashlib import sha256
from math import fsum
from statistics import mean
from unittest.mock import patch

from wide_transfer import acquired_readout_roles as readout
from wide_transfer import contextual_readout_contrasts as pooled
from wide_transfer import readout_history_contrasts as history
from wide_transfer import readout_history_proposals as proposals
from wide_transfer import repeated_readout_evidence as repeated


CONTROL = proposals.control
MODES = ('latest', 'ordered', *pooled.MODES)
CANDIDATES = ('latest', *pooled.MODES, 'ordered')


class PassiveMarkers(repeated.RepeatedEvidence):
    markers = ()

    def discover(self, *args, **kwargs):
        roles, cues, passive = super().discover(*args, **kwargs)
        self.markers = pooled.candidate_markers(self.paths, passive)
        return roles, cues, passive


def control(reference, horizon, rules, *, evidence=False):
    if rules and rules[0][0][0] == pooled.TAG:
        return pooled.restore(reference, rules, evidence=evidence)
    return CONTROL(reference, horizon, rules, evidence=evidence)


def raw_records(records):
    return tuple((value, tuple(history.Commitment(visit.cue, visit.command, tuple(
        tuple(reading.token for reading in readings) for readings in visit.readings)) for visit in visits))
                 for value, visits in records)


def estimate(contrast, visits):
    coefficients = contrast.coefficients
    if contrast.mode in pooled.MODES:
        return fsum(amount * coefficients.get((visit.command, key), 0.) for visit in visits
                    for key, amount in pooled.features(visit.cue, visit.readings, contrast.alignment).items())
    return fsum(coefficients.get((visit.command, key), 0.) for visit in visits
                for key in history.features(visit.cue, visit.readings, contrast.mode))


def fit_summary(records, roles, commands, mode):
    return (pooled.fit(records, roles, mode=mode) if mode in pooled.MODES
            else history.fit(records, commands, mode))


def select_summary(records, raw, roles, commands):
    """Rank candidate summaries on randomized outcomes excluded from their fits."""
    cross_validation = []
    for mode in CANDIDATES:
        data = records if mode in pooled.MODES else raw
        errors = []
        for fold in range(4):
            train = tuple(row for index, row in enumerate(data) if index % 4 != fold)
            check = data[fold::4]
            contrast = fit_summary(train, roles, commands, mode)
            anchor = mean(value - estimate(contrast, visits) for value, visits in train)
            errors.extend((value - estimate(contrast, visits) - anchor) ** 2 for value, visits in check)
        cross_validation.append((mode, mean(errors)))
    return tuple(cross_validation)


class Fit(proposals.Fit):
    def build(self, *args, **kwargs):
        self.survey = PassiveMarkers(aggregate=False)
        self.details.update(history_markers=(), history_recodings=0, history_selected_mode='', history_cross_validation=())
        with (patch.object(proposals, 'control', control),
              patch.object(repeated, 'RepeatedEvidence', return_value=self.survey)):
            options, status, receipt = super().build(*args, **kwargs)
        return tuple((gain, rules[0][0][0], rules) for gain, _, rules in options), status, receipt

    def fit(self, sample, reference, roles, passive, cues, commands, seed, timing):
        if not timing:
            raise ValueError('scoped readings require checked source timing')
        markers = self.survey.markers
        records, loss = pooled.randomized_records(sample, reference, roles, passive, markers, cues, commands, seed)
        visits = sum(len(visited) for _, visited in records)
        if loss or not visits:
            return {}, len(records) + loss, loss, '', 0
        signature = sha256(repr(records).encode()).hexdigest()
        raw = raw_records(records) if self.mode not in pooled.MODES else ()
        comparison = select_summary(records, raw, roles, commands) if self.mode == 'selected' else ()
        mode = min(comparison, key=lambda item: item[1])[0] if comparison else self.mode
        contrast = fit_summary(records if mode in pooled.MODES else raw, roles, commands, mode)
        if mode in pooled.MODES:
            encoded = pooled.encode(contrast, roles, passive, markers)
            recodings = len(contrast.alignment) // 2
        else:
            encoded = history.encode(contrast, roles, passive)
            recodings = 0
        self.proposal = encoded if contrast.decisions else None
        self.details.update(history_fit_sha256=signature, history_visits=visits,
                            learned_history_cues=tuple(sorted(contrast.decisions)),
                            history_markers=markers, history_recodings=recodings,
                            history_selected_mode=mode, history_cross_validation=comparison)
        placeholders = {(cue,): actions[0] for cue, actions in contrast.decisions.items()}
        return placeholders, len(records), 0, signature, 0


def build(portfolio, world, reference, capability, deadline, seed, floor, score, *, mode):
    if mode not in (*MODES, 'selected'):
        raise ValueError('provide a registered public-reading representation')
    candidate = Fit(mode, proposals.MAX_ROLES)
    with patch.object(readout, 'build', candidate.build):
        options, status, receipt = portfolio.compare(world, reference, capability, deadline, seed, floor, score, timed=True)
    return options, status, dict(receipt, **candidate.details)
