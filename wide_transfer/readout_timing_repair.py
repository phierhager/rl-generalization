"""Recheck an archived producer's timing before proposing the previous decision rule."""

from collections import Counter
from random import Random
from weakref import WeakKeyDictionary

from wide_transfer import acquired_readout_roles as readout
from wide_transfer import compact_readout_development as compact
from wide_transfer import persistent_event_feedback as event
from wide_transfer import transposed_readout_repair as previous
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


LAGS = (1, 2, 3)
PROBES = readout.ABLATION_RESETS


def arrivals(trial, role, passive):
    path = event.readings(trial)
    counts = Counter()
    for index, token in enumerate(path):
        if token != role.cue or index+max(LAGS) >= len(path):
            continue
        window = [(lag, path[index+lag]) for lag in LAGS if path[index+lag] not in passive]
        if len(window) == 1 and window[0][1] in role.tokens:
            counts[window[0]] += 1
    return counts


def assignment(count, seed):
    block = list(range(count+1))*PROBES
    Random(f'archived-readout-timing:{seed}').shuffle(block)
    return block


def supported_delays(role, packets):
    folds = [{item for trial in packets[side::2] for item in trial} for side in (0, 1)]
    agreed = folds[0] & folds[1]
    if (sum(bool(trial) for trial in packets) < PROBES-1
            or {token for _, token in agreed} != set(role.tokens)):
        return ()
    return tuple(sorted({lag for lag, _ in agreed}))


def measure(world, reference, capability, floor, score, seed, rules):
    (header, empty), *decisions = rules
    tag, mode, codes, passive, *payload = header
    roles = tuple(readout.Role(*code) for code in codes)
    passive = frozenset(passive)
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    reports = [[] for _ in roles]
    evidence = []
    ordinary = capability.catalogue.ordinary
    for active in assignment(len(roles), seed):
        actor = readout.ReadoutPolicy(reference, roles[active:active+1], passive, None, evidence=True)
        trial, raw, charge, valid = authenticated_reset(world, reader, DeadlineController(actor), ordinary, floor, score)
        measured = tuple(tuple(sorted(arrivals(trial, role, passive).items())) for role in roles)
        evidence.append((active, raw, charge, valid, measured))
        if not valid or raw < floor:
            return (), tuple(evidence), 'mode_mismatch' if not valid else 'ordinary_loss'
        for index, packets in enumerate(measured):
            if active == index:
                reports[index].append(dict(packets))
            elif packets:
                return (), tuple(evidence), 'unsupported'

    revised = []
    for role, packets in zip(roles, reports, strict=True):
        delays = supported_delays(role, packets)
        if not delays:
            return (), tuple(evidence), 'unsupported'
        revised.append((role.cue, role.command, delays, role.tokens))
    if tuple(revised) == codes:
        return (), tuple(evidence), 'unchanged'
    return (((tag, mode, tuple(revised), tuple(sorted(passive)), *payload), empty), *decisions), tuple(evidence), 'rebound'


class Repair(previous.Repair):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.timing_checked = WeakKeyDictionary()

    def propose(self, propose, world, reference, capability, deadline, seed, floor, score):
        args = world, reference, capability, deadline, seed, floor, score
        saved = self.archives.get(world)
        recent = tuple(self.recent.get(world, ()))
        if (saved is None or saved.rules[0][0][0] != compact.TAG or len(recent) < 2
                or not any(not any(readings) for readings in zip(*recent, strict=True))
                or self.timing_checked.get(world) == saved.rules):
            return super().propose(propose, *args)

        start = world.spent
        roles = saved.rules[0][0][2]
        if start+(len(roles)+1)*PROBES*(world.interface.horizon+1) > deadline:
            return super().propose(propose, *args)
        self.timing_checked[world] = saved.rules
        fitted, resets, status = measure(world, reference, capability, floor, score, seed, saved.rules)
        if world.spent-start != sum(row[2] for row in resets):
            raise ValueError('timing evidence must charge every probe')
        evidence = dict(timing_status=status, timing_resets=resets, timing_charge=world.spent-start,
                        timing_original_rule=saved.rules)
        if fitted or status in ('mode_mismatch', 'ordinary_loss'):
            return (((0., compact.TAG, fitted),) if fitted else ()), ('complete' if fitted else 'mode_mismatch'), dict(
                evidence, start=start, fit_charge=world.spent-start, global_charge=0, scope_charge=0)
        options, outcome, source = super().propose(propose, *args)
        return options, outcome, dict(source, **evidence, start=start,
                                      fit_charge=source['fit_charge']+evidence['timing_charge'])
